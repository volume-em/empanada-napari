import numpy as np
from napari.components import ViewerModel

from empanada_napari._smart_merge import merge_and_filter, smart_merge


def test_merge_requires_a_long_enough_border():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[0:10, 0:10] = 7
    labels[0:10, 10:20] = 3  # shares 10 sides with label 7
    labels[10:20, 0:3] = 9   # shares 3 sides with label 7

    result, merged, removed = merge_and_filter(labels, min_border=10, max_size=0)

    assert result[5, 5] == 3, 'merged labels keep the smallest ID'
    assert result[15, 1] == 9
    assert (merged, removed) == (1, 0)


def test_enclosed_labels_merge_regardless_of_border():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[0:10, 0:10] = 1
    labels[5, 5] = 2   # enclosed by label 1: 4 shared sides
    labels[0, 0] = 3   # in label 1's corner, but touches the image edge

    result, merged, removed = merge_and_filter(labels, min_border=10, max_size=1)

    assert result[5, 5] == 1
    assert result[0, 0] == 0
    assert (merged, removed) == (1, 1)


def test_filter_runs_after_merge():
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[0:2, 0:2] = 1
    labels[0:2, 2:4] = 2  # 4 px each, 8 px once merged
    labels[6:8, 6:8] = 3

    result, merged, removed = merge_and_filter(labels, min_border=2, max_size=5)

    assert set(np.unique(result)) == {0, 1}
    assert np.count_nonzero(result) == 8
    assert (merged, removed) == (1, 1)


def test_patches_never_merge_across_slices(qtbot):
    labels = np.zeros((2, 10, 10), dtype=np.int32)
    labels[0, :, :5] = 1
    labels[1, :, :5] = 2  # stacked on label 1: 50 shared faces in 3D

    viewer = ViewerModel()
    labels_layer = viewer.add_labels(labels, name='labels')
    widget = smart_merge()
    widget(viewer=viewer, labels_layer=labels_layer, apply_to='2D patches', min_border=10, max_size=0)
    qtbot.waitUntil(lambda: len(viewer.layers) == 2)

    result = viewer.layers['Smart_merged_labels'].data
    np.testing.assert_array_equal(result, labels)
    np.testing.assert_array_equal(labels_layer.data, labels)
