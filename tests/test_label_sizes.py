import dask.array as da
import numpy as np
import pytest
import zarr

from empanada_napari._label_sizes import measure_label_sizes


@pytest.mark.parametrize('backend', ['numpy', 'dask', 'zarr'])
def test_measure_label_sizes_across_chunks(backend):
    """
    Labels are counted correctly when they span chunks or are split into pieces.
    """
    labels = np.zeros((5, 7, 9), dtype=np.uint32)
    labels[1:5, 1:7, 2:9] = 2
    labels[0, 0, 0] = 9
    labels[4, 0, 0] = 9
    if backend == 'dask':
        labels = da.from_array(labels, chunks=(2, 3, 4))
    elif backend == 'zarr':
        labels = zarr.array(labels, chunks=(2, 3, 4))

    result = measure_label_sizes(labels)

    assert result['label'].tolist() == [2, 9]
    assert result['size'].tolist() == [168, 2]
    for label, position in zip(result['label'], result['position']):
        assert labels[tuple(position)] == label


def test_measure_label_sizes_per_slice():
    """
    With per_slice, the same label ID in two slices counts as two instances.
    """
    labels = np.zeros((2, 5, 6), dtype=np.int32)
    labels[0, 1, 2] = 7
    labels[1, 1:3, 2:4] = 7

    assert measure_label_sizes(labels)['size'].tolist() == [5]
    assert measure_label_sizes(labels, per_slice=True)['size'].tolist() == [1, 4]
    assert measure_label_sizes(labels, per_slice=True, plane=1)['size'].tolist() == [4]
