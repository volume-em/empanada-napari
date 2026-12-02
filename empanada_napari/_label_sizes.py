import itertools

import numpy as np


def _read_in_blocks(image):
    r"""Yield (offset, block) pieces of an image, reading one chunk at a time."""
    # dask arrays have chunksize, zarr arrays have chunks, numpy arrays have neither
    default_shape = (256,) * 2 if image.ndim == 2 else (128,) * 3
    block_shape = getattr(image, 'chunksize', None) or getattr(image, 'chunks', None) or default_shape

    block_starts = [range(0, length, step) for length, step in zip(image.shape, block_shape)]
    for offset in itertools.product(*block_starts):
        block = tuple(slice(start, start + step) for start, step in zip(offset, block_shape))
        yield offset, np.asarray(image[block])


def measure_label_sizes(data, per_slice=False, plane=None, cancelled=None):
    r"""Count the pixels/voxels of each label, per slice of the first axis if per_slice is set.

    Returns arrays of label, size, sample (slice index, or -1) and position, or None if cancelled.
    """
    if not (np.issubdtype(data.dtype, np.integer) or np.issubdtype(data.dtype, np.bool_)):
        raise ValueError('Label IDs must be integers.')
    if plane is not None and not 0 <= plane < data.shape[0]:
        raise ValueError('The current slice is outside the labels layer.')

    if not per_slice:
        samples = [-1]
    elif plane is None:
        samples = range(data.shape[0])
    else:
        samples = [plane]

    sizes = {}
    positions = {}
    for sample in samples:
        image = data[sample] if per_slice else data
        for offset, block in _read_in_blocks(image):
            if cancelled is not None and cancelled():
                return None

            labels, first_pixels, counts = np.unique(block, return_index=True, return_counts=True)
            for label, first_pixel, count in zip(labels, first_pixels, counts):
                if label == 0:
                    continue
                key = (sample, int(label))
                sizes[key] = sizes.get(key, 0) + int(count)
                if key not in positions:
                    pixel = np.unravel_index(first_pixel, block.shape)
                    position = [start + i for start, i in zip(offset, pixel)]
                    positions[key] = [sample] + position if per_slice else position

    keys = sorted(sizes)
    return {
        'label': np.array([label for _, label in keys], dtype=data.dtype),
        'size': np.array([sizes[key] for key in keys], dtype=np.uint64),
        'sample': np.array([sample for sample, _ in keys], dtype=int),
        'position': np.array([positions[key] for key in keys], dtype=int).reshape(-1, data.ndim),
    }


def size_histogram_edges(sizes, bins=30, log_scale=False):
    r"""Build linear or log bins, including empty/constant inputs."""
    if len(sizes) == 0:
        return np.geomspace(1, 10, bins + 1) if log_scale else np.linspace(0.5, 1.5, bins + 1)
    low, high = float(np.min(sizes)), float(np.max(sizes))
    if low == high:
        low, high = max(0.5, low - 0.5), high + 0.5
    if log_scale:
        return np.geomspace(low, high, bins + 1)
    return np.linspace(low, high, bins + 1)


def bin_of(edges, values):
    r"""Return the histogram bin of each value, matching np.histogram."""
    bins = np.searchsorted(edges, values, side='right') - 1
    # np.histogram puts values on the last edge in the last bin
    return np.clip(bins, 0, len(edges) - 2)
