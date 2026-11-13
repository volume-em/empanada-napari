import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from napari.components import ViewerModel

from empanada_napari._size_histogram import SizeHistogramWidget


@pytest.fixture
def histogram(qtbot):
    viewer = ViewerModel()
    labels = np.zeros((3, 12, 14), dtype=np.uint32)
    labels[0, 1, 2] = 7
    labels[1, 2:4, 3:5] = 7
    labels[2, 5:8, 6:9] = 900
    layer = viewer.add_labels(labels, name='mitochondria')

    widget = SizeHistogramWidget(viewer)
    qtbot.addWidget(widget)
    widget.controls.measure.value = '3D image or z-stack'
    yield widget, viewer, layer
    widget.close()


def measure(widget, qtbot):
    widget.measure_button.click()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=10000)


def click_bin(widget, size):
    widget.canvas.draw()
    x, y = widget.axes.transData.transform((size, 0.5))
    event = MouseEvent('button_press_event', widget.canvas, x, y, button=1)
    widget.canvas.callbacks.process('button_press_event', event)


def test_click_bin_and_locate_instance(histogram, qtbot):
    """
    Clicking a bin lists its instances, and Locate jumps to the selected one.
    """
    widget, viewer, layer = histogram
    measure(widget, qtbot)
    assert widget._measurements['size'].tolist() == [5, 9]

    widget.controls.bins.value = 1
    click_bin(widget, 5)
    assert widget.table.rowCount() == 2

    widget.table.selectRow(1)
    widget.locate_button.click()
    assert layer.selected_label == 900
    assert viewer.dims.current_step[0] == 2


def test_reference_is_shown_with_another_layer(histogram, qtbot):
    """
    A kept reference stays on the plot when another layer of the same shape is measured.
    """
    widget, viewer, layer = histogram
    measure(widget, qtbot)
    widget.keep_reference_button.click()

    merged = viewer.add_labels(np.where(layer.data > 0, 7, 0), name='merged')
    widget.controls.labels_layer.value = merged
    measure(widget, qtbot)
    assert widget._measurements['size'].tolist() == [14]
    assert widget._reference['sizes'].tolist() == [5, 9]

    widget.comparison.value = 'Side by side'
    assert len(widget.canvas.figure.axes) == 2

    widget.clear_reference_button.click()
    assert len(widget.canvas.figure.axes) == 1


def test_current_image_measures_the_slider_slice(histogram, qtbot):
    """
    Current image measures the slice under the slider, and a reference from another slice is cleared.
    """
    widget, viewer, layer = histogram
    viewer.dims.set_current_step(0, 1)
    widget.controls.measure.value = 'Current image'
    measure(widget, qtbot)
    assert widget._measurements['size'].tolist() == [4]

    widget.keep_reference_button.click()
    viewer.dims.set_current_step(0, 2)
    measure(widget, qtbot)
    assert widget._measurements['size'].tolist() == [9]
    assert widget._reference is None
