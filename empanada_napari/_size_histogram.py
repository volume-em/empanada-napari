from functools import partial
from threading import Event

import napari
import numpy as np
from magicgui import magicgui
from magicgui.widgets import ComboBox
from qtpy.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QLabel, QPushButton, QScrollArea, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from napari.qt.threading import thread_worker
from napari.utils.theme import get_theme

from empanada_napari._label_sizes import bin_of, measure_label_sizes, size_histogram_edges
from empanada_napari.utils import enable_layer_rename_refresh

# Measure modes, named like Filter Labels' "Apply to" options.
CURRENT_IMAGE = 'Current image'
PATCHES = '2D patches'
VOLUME = '3D image or z-stack'


def _disconnect_events(viewer, widget, cancel, *_):
    cancel.set()
    # Disconnect by receiver: Qt may already have destroyed the widget.
    for source in (viewer, viewer.layers):
        for emitter in source.events.emitters.values():
            emitter.disconnect(widget)


def _style_axes(ax, background, foreground, xlabel, log_scale):
    ax.clear()
    ax.set_facecolor(background)
    ax.tick_params(colors=foreground)
    for spine in ax.spines.values():
        spine.set_color(foreground)
    if log_scale:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel, color=foreground)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))


class SizeHistogramWidget(QWidget):
    def __init__(self, viewer: napari.viewer.Viewer):
        super().__init__()
        self.viewer = viewer
        self._cancel = Event()
        self._worker = None
        self._layer = None
        self._measurements = None
        self._measured_scope = None
        self._reference = None
        self._bin_instances = []

        self.controls = self._create_controls()
        self._create_layout()
        self._connect_events()
        self._draw_histogram()
        self._on_layers_changed()

    # ---------------- Widget construction ----------------
    def _create_controls(self):
        @magicgui(
            call_button=False,
            layout='vertical',
            labels_layer=dict(label='Labels layer'),
            measure=dict(widget_type='RadioButtons', label='Measure', choices=[CURRENT_IMAGE, PATCHES, VOLUME],
                         value=CURRENT_IMAGE),
            bins=dict(widget_type='SpinBox', label='Bins', min=1, max=200, value=30),
            log_scale=dict(widget_type='CheckBox', label='Log size axis', value=False),
        )
        def controls(
            labels_layer: napari.layers.Labels,
            measure,
            bins,
            log_scale,
        ):
            pass
        # Use the injected viewer for magicgui layer choices.
        controls.labels_layer.choices = self._label_choices
        return controls

    def _create_layout(self):
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        scroll.setWidget(content)
        outer_layout.addWidget(scroll)
        layout.addWidget(self.controls.native)
        self.measure_button = QPushButton('Measure')
        self.measure_button.clicked.connect(self._measure_sizes)
        layout.addWidget(self.measure_button)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.hide()
        layout.addWidget(self.status)
        self._create_plot(layout)
        self._create_instance_list(layout)

    def _create_plot(self, layout):
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(4, 3), constrained_layout=True))
        self.axes = self.canvas.figure.subplots()
        self.canvas.setMinimumSize(280, 220)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, stretch=1)
        self.canvas.mpl_connect('button_press_event', self._select_bin)
        self.summary = QLabel('No instances measured.')
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        buttons = QHBoxLayout()
        self.keep_reference_button = QPushButton('Keep reference')
        self.clear_reference_button = QPushButton('Clear reference')
        self.keep_reference_button.clicked.connect(self._keep_reference)
        self.clear_reference_button.clicked.connect(self._clear_reference)
        self.comparison = ComboBox(choices=['Overlay', 'Side by side'], value='Overlay',
                                   tooltip='How to show the kept reference.')
        buttons.addWidget(self.keep_reference_button)
        buttons.addWidget(self.clear_reference_button)
        buttons.addWidget(self.comparison.native)
        layout.addLayout(buttons)

    def _create_instance_list(self, layout):
        self.selection_text = QLabel('Click a bin to inspect its instances.')
        self.selection_text.setWordWrap(True)
        layout.addWidget(self.selection_text)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Patch / slice', 'Label ID', 'Size'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMaximumHeight(150)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.table)
        self.locate_button = QPushButton('Locate instance')
        self.locate_button.clicked.connect(self._locate_instance)
        layout.addWidget(self.locate_button)

    def _connect_events(self):
        enable_layer_rename_refresh(self.controls, viewer=self.viewer)
        self.controls.labels_layer.changed.connect(self._on_layer_changed)
        self.controls.measure.changed.connect(self._on_scope_changed)
        self.controls.bins.changed.connect(self._draw_histogram)
        self.controls.log_scale.changed.connect(self._draw_histogram)
        self.comparison.changed.connect(self._draw_histogram)
        events = self.viewer.layers.events
        for emitter in (events.inserted, events.removed, events.reordered):
            emitter.connect(self._on_layers_changed)
        self.viewer.events.theme.connect(self._draw_histogram)
        self.destroyed.connect(partial(_disconnect_events, self.viewer, self, self._cancel))

    # ---------------- Layer selection and measuring ----------------
    def _label_choices(self, *_):
        return [layer for layer in self.viewer.layers if isinstance(layer, napari.layers.Labels)]

    def _on_layers_changed(self, *_):
        self.controls.labels_layer.reset_choices()
        layers = self._label_choices()
        if self.controls.labels_layer.value is None and layers:
            active = self.viewer.layers.selection.active
            self.controls.labels_layer.value = active if active in layers else layers[0]
        self._on_layer_changed()

    def _on_layer_changed(self, *_):
        layer = self.controls.labels_layer.value
        if layer is not self._layer:
            self._layer = layer
            self._on_scope_changed()

    def _on_scope_changed(self, *_):
        layer = self.controls.labels_layer.value
        is_3d = layer is not None and layer.ndim == 3
        self.controls.measure.enabled = is_3d
        if not is_3d:
            with self.controls.measure.changed.blocked():
                self.controls.measure.value = CURRENT_IMAGE
        self._measurements = None
        self._set_status('')
        self._draw_histogram()

    def _measurement_scope(self):
        layer = self.controls.labels_layer.value
        if layer is None:
            raise ValueError('Select a labels layer.')
        if layer.multiscale or layer.ndim not in (2, 3):
            raise ValueError('Select a single-resolution 2D image or 3D labels array.')
        if layer.ndim == 2 or self.controls.measure.value == VOLUME:
            return layer, False, None
        # Like Filter Labels, patches and the current image are slices along the first axis.
        if self.controls.measure.value == PATCHES:
            return layer, True, None
        return layer, True, self.viewer.dims.current_step[0]

    def _set_status(self, text):
        # Only show the status when there is something to act on or wait for.
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _measure_sizes(self):
        try:
            layer, per_slice, plane = self._measurement_scope()
        except ValueError as error:
            self._set_status(str(error))
            return
        self._measured_scope = (tuple(layer.data.shape), per_slice, plane)
        self.controls.enabled = False
        self.measure_button.setEnabled(False)
        self._set_status('Measuring instance sizes…')

        self._worker = thread_worker(measure_label_sizes, ignore_errors=True)(
            layer.data, per_slice=per_slice, plane=plane, cancelled=self._cancel.is_set,
        )
        self._worker.returned.connect(self._show_measurements)
        self._worker.errored.connect(self._measurement_error)
        self._worker.finished.connect(self._measurement_finished)
        self._worker.start()

    def _show_measurements(self, measurements):
        if measurements is None:
            return  # cancelled because the widget was closed
        # A reference from another shape, mode or slice can't be compared.
        if self._reference is not None and self._reference['scope'] != self._measured_scope:
            self._reference = None
        self._measurements = measurements
        self._set_status('')
        self._draw_histogram()

    def _measurement_error(self, error):
        self._set_status(f'Could not measure labels: {error}')

    def _measurement_finished(self):
        self._worker = None
        self.controls.enabled = True
        self.measure_button.setEnabled(True)

    # ---------------- Plotting and instance inspection ----------------
    def _draw_histogram(self, *_):
        reference = self._reference
        self.comparison.enabled = reference is not None
        side_by_side = reference is not None and self.comparison.value == 'Side by side'
        reference_axes = self._create_axes(side_by_side)
        self._clear_selection()

        sizes = np.array([]) if self._measurements is None else self._measurements['size']
        if reference is None:
            all_sizes = sizes
        else:
            all_sizes = np.concatenate([sizes, reference['sizes']])
        self._edges = size_histogram_edges(all_sizes, self.controls.bins.value, self.controls.log_scale.value)

        self.axes.hist(sizes, bins=self._edges, label='Current', color='tab:blue')
        if reference is not None:
            self._draw_reference(reference, reference_axes, side_by_side)

        self._update_summary(sizes)
        self.keep_reference_button.setEnabled(len(sizes) > 0)
        self.clear_reference_button.setEnabled(reference is not None)
        self.canvas.draw_idle()

    def _create_axes(self, side_by_side):
        r"""Add one plot, or two side by side, and return the axes for the reference."""
        figure = self.canvas.figure
        figure.clear()
        if side_by_side:
            reference_axes, self.axes = figure.subplots(1, 2, sharex=True, sharey=True)
        else:
            reference_axes = self.axes = figure.subplots()

        background, foreground = self._theme_colors()
        figure.set_facecolor(background)
        for ax in figure.axes:
            _style_axes(ax, background, foreground, self._size_label(), self.controls.log_scale.value)
        figure.axes[0].set_ylabel('Instances', color=foreground)
        return reference_axes

    def _theme_colors(self):
        theme = get_theme(self.viewer.theme)
        return theme.background.as_hex(), theme.text.as_hex()

    def _draw_reference(self, reference, reference_axes, side_by_side):
        name = f'Reference: {reference["name"]}'
        if side_by_side:
            _, foreground = self._theme_colors()
            reference_axes.hist(reference['sizes'], bins=self._edges, label=name, color='tab:orange')
            reference_axes.set_title('Reference', fontsize='small', color=foreground)
            self.axes.set_title('Current', fontsize='small', color=foreground)
        else:
            reference_axes.hist(reference['sizes'], bins=self._edges, label=name, color='tab:orange',
                                histtype='step', linewidth=1.5)
            self.axes.legend()

    def _size_label(self):
        layer = self.controls.labels_layer.value
        if layer is not None and layer.ndim == 3 and self.controls.measure.value == VOLUME:
            return 'Volume (voxels)'
        return 'Area (pixels)'

    def _update_summary(self, sizes):
        if self._measurements is None:
            self.summary.setText('No instances measured.')
        elif len(sizes) == 0:
            self.summary.setText('No instances found.')
        else:
            count = f'Instances: {len(sizes):,}'
            minimum = f'Minimum: {int(sizes.min()):,}'
            median = f'Median: {np.median(sizes):,.1f}'
            maximum = f'Maximum: {int(sizes.max()):,}'
            self.summary.setText(f'{count}\n{minimum}    {median}    {maximum}')

    def _keep_reference(self):
        self._reference = {
            'sizes': self._measurements['size'].copy(),
            'name': self.controls.labels_layer.value.name,
            'scope': self._measured_scope,
        }
        self._draw_histogram()

    def _clear_reference(self):
        self._reference = None
        self._draw_histogram()

    def _clear_selection(self):
        self._bin_instances = []
        self.table.setRowCount(0)
        self.locate_button.setEnabled(False)
        self.selection_text.setText('Click a bin to inspect its instances.')

    def _select_bin(self, event):
        # Ignore zoom/pan clicks and clicks outside the current histogram.
        if event.inaxes != self.axes or event.button != 1 or self.canvas.toolbar.mode:
            return
        if self._measurements is None:
            return
        edges = self._edges
        if not edges[0] <= event.xdata <= edges[-1]:
            return

        clicked_bin = bin_of(edges, event.xdata)
        instances = np.flatnonzero(bin_of(edges, self._measurements['size']) == clicked_bin)
        self._fill_table(instances)
        low, high = edges[clicked_bin], edges[clicked_bin + 1]
        self.selection_text.setText(f'Selected bin: {low:,.3g}–{high:,.3g} · {len(instances):,} instances')
        if len(instances):
            self.table.selectRow(0)

    def _fill_table(self, instances):
        self._bin_instances = instances
        self.table.setRowCount(len(instances))
        for row, instance in enumerate(instances):
            sample = self._measurements['sample'][instance]
            label = self._measurements['label'][instance]
            size = self._measurements['size'][instance]
            # sample is -1 when the whole array was measured at once
            values = ['—' if sample == -1 else sample, label, size]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(str(value)))

    def _selection_changed(self, *_):
        self.locate_button.setEnabled(self.table.currentRow() >= 0)

    def _locate_instance(self):
        instance = self._bin_instances[self.table.currentRow()]
        layer = self.controls.labels_layer.value
        world = layer.data_to_world(self._measurements['position'][instance])

        # The viewer can have more dimensions than the layer; the layer's come last.
        layer_dims = range(self.viewer.dims.ndim - layer.ndim, self.viewer.dims.ndim)
        self.viewer.dims.set_point(layer_dims, world)

        # The camera centre holds up to three spatial coordinates.
        spatial_dims = min(3, layer.ndim)
        center = list(self.viewer.scene.camera.center)
        center[-spatial_dims:] = world[-spatial_dims:]
        self.viewer.scene.camera.center = center

        self.viewer.layers.selection.active = layer
        layer.selected_label = int(self._measurements['label'][instance])

    def closeEvent(self, event):
        _disconnect_events(self.viewer, self, self._cancel)
        super().closeEvent(event)
