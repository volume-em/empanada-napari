from collections import defaultdict

import napari
import numpy as np
from magicgui import magicgui
from skimage.util import map_array
from empanada_napari.utils import enable_layer_rename_refresh


def count_shared_borders(labels):
    r"""Count the pixel sides shared by each pair of touching labels; the image edge counts as label 0."""
    padded = np.pad(labels, 1)
    pairs = []
    for axis in range(padded.ndim):
        # compare every pixel with its neighbour along this axis
        before = np.moveaxis(padded, axis, 0)[:-1]
        after = np.moveaxis(padded, axis, 0)[1:]
        touching = before != after
        pairs.append(np.stack([before[touching], after[touching]], axis=1))

    pairs = np.sort(np.concatenate(pairs), axis=1)
    pairs, counts = np.unique(pairs, axis=0, return_counts=True)
    return {(a, b): count for (a, b), count in zip(pairs.tolist(), counts.tolist())}


def _merged_id(merged_into, label):
    # follow a chain of merges, e.g. A -> B -> C, to the label that survives
    while label in merged_into:
        label = merged_into[label]
    return label


def merge_touching_labels(labels, min_border):
    r"""Merge labels that share a long border, or where one encloses the other.

    Each merged group keeps its smallest label ID.
    """
    borders = count_shared_borders(labels)

    # total boundary of each label, including where it touches background
    boundary = defaultdict(int)
    for (a, b), count in borders.items():
        boundary[a] += count
        boundary[b] += count

    merged_into = {}
    for (a, b), count in borders.items():
        if a == 0:
            continue  # touches background, nothing to merge
        enclosed = count == boundary[a] or count == boundary[b]
        if count >= min_border or enclosed:
            a, b = _merged_id(merged_into, a), _merged_id(merged_into, b)
            if a != b:
                merged_into[max(a, b)] = min(a, b)

    if not merged_into:
        return labels, 0

    old_ids = np.array(list(merged_into))
    new_ids = np.array([_merged_id(merged_into, label) for label in old_ids])
    to_merge = np.isin(labels, old_ids)
    labels = labels.copy()
    labels[to_merge] = map_array(labels[to_merge], old_ids, new_ids)
    return labels, len(old_ids)


def remove_small_labels(labels, max_size):
    r"""Remove labels with max_size pixels/voxels or fewer."""
    label_ids, sizes = np.unique(labels, return_counts=True)
    small_ids = label_ids[(sizes <= max_size) & (label_ids != 0)]
    labels = labels.copy()
    labels[np.isin(labels, small_ids)] = 0
    return labels, len(small_ids)


def merge_and_filter(labels, min_border, max_size):
    r"""Merge touching labels, then remove the small ones left over; 0 skips a step."""
    merged = removed = 0
    if min_border:
        labels, merged = merge_touching_labels(labels, min_border)
    if max_size:
        labels, removed = remove_small_labels(labels, max_size)
    return labels, merged, removed


def _smart_merge(labels, apply_to, plane, min_border, max_size):
    if labels.ndim == 3 and apply_to == 'Current image':
        labels[plane], merged, removed = merge_and_filter(labels[plane], min_border, max_size)

    elif labels.ndim == 3 and apply_to == '2D patches':
        merged = removed = 0
        for patch in range(labels.shape[0]):
            labels[patch], patch_merged, patch_removed = merge_and_filter(labels[patch], min_border, max_size)
            merged += patch_merged
            removed += patch_removed

    else:
        labels, merged, removed = merge_and_filter(labels, min_border, max_size)

    return labels, merged, removed


def smart_merge():
    from napari.qt.threading import thread_worker

    apply_options = ['Current image', '2D patches', '3D image or z-stack']

    gui_params = dict(
        apply_to=dict(widget_type='RadioButtons', label='Apply to:', choices=apply_options, value=apply_options[0],
                      tooltip='Apply to a single image, a 2D tile stack or a 3D image/z-stack.'),
        min_border=dict(widget_type='SpinBox', label='Min shared border:', value=10, min=0, max=10000000,
                        tooltip='Merge labels sharing this many pixel sides (voxel faces in 3D). 0 skips.'),
        max_size=dict(widget_type='SpinBox', label='Max size to remove:', value=32, min=0, max=10000000,
                      tooltip='Then remove labels this size or smaller (see Size Histogram). 0 skips.'),
    )

    @magicgui(
        call_button='Merge and filter',
        layout='vertical',
        **gui_params
    )
    def widget(
            viewer: napari.viewer.Viewer,
            labels_layer: napari.layers.Labels,
            apply_to,
            min_border,
            max_size,
    ):
        if labels_layer is None:
            return

        labels = np.asarray(labels_layer.data).copy()
        if apply_to == '3D image or z-stack' and labels.ndim != 3:
            print('Apply 3D checked, but labels are not 3D. Ignoring.')
            return

        plane = viewer.dims.current_step[0]

        def _show_result(result):
            labels, merged, removed = result
            print(f'Merged {merged} labels into their neighbours and removed {removed} small labels.')
            name = f'Smart_merged_{labels_layer.name}'
            viewer.add_labels(labels, name=name, scale=labels_layer.scale, translate=labels_layer.translate)

        def _enable_button():
            widget.call_button.enabled = True

        run = thread_worker(_smart_merge, progress={'desc': 'Smart Merge'})
        worker = run(labels, apply_to, plane, min_border, max_size)
        worker.returned.connect(_show_result)
        worker.finished.connect(_enable_button)
        widget.call_button.enabled = False
        worker.start()

    enable_layer_rename_refresh(widget)
    return widget
