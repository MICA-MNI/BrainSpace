""" Test brainspace.utils.parcellation """


import pytest

import numpy as np

from brainspace.utils import parcellation as parc


parametrize = pytest.mark.parametrize


testdata_consecutive = [
    # default start_from = 0 and dtype
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.int64),
     {},
     np.array([0, 2, 2, 1, 1, 1], dtype=np.int64)),

    # default start_from = 0 and dtype
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.uint8),
     {'start_from': 0},
     np.array([0, 2, 2, 1, 1, 1], dtype=np.uint8)),

    # default start_from = 1 and dtype
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.float64),
     {'start_from': 1},
     np.array([1, 3, 3, 2, 2, 2], dtype=np.float64)),
]

testdata_relabel = [
    # default new_labels = None => consecutive
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.int64),
     {},
     np.array([0, 2, 2, 1, 1, 1], dtype=np.int64)),

    # with new_labels as array
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.uint8),
     {'new_labels': np.array([2, 2, 3])},
     np.array([2, 3, 3, 2, 2, 2], dtype=np.uint8)),

    # without some labels
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.uint8),
     {'new_labels': np.array([2, 3])},
     np.array([2, 3, 3, 3, 3, 3], dtype=np.uint8)),

    # with new_labels as dict
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.float64),
     {'new_labels': {1: 0, 2: 4, 3: 1}},
     np.array([0, 1, 1, 4, 4, 4], dtype=np.float64)),

    # without some labels
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.float64),
     {'new_labels': {1: 0, 3: 1}},
     np.array([0, 1, 1, 2, 2, 2], dtype=np.float64)),
]


testdata_correspondence = [
    # dict correspondence
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.int64),
     np.array([0, 2, 2, 1, 1, 1], dtype=np.int64),
     {1: 0, 3: 2, 2: 1}),

    # dict correspondence with more input labels
    (np.array([3, 1, 1, 2, 2, 2], dtype=np.uint8),
     np.array([2, 3, 3, 2, 2, 2], dtype=np.uint8),
     {1: 3, 2: 2}),

    # dict correspondence with more ref labels
    (np.array([3, 1, 1, 2, 2, 2], dtype=np.float64),
     np.array([4, 3, 3, 6, 1, 1], dtype=np.float64),
     {1: 3, 2: 1, 3: 4}),
]


testdata_overlap = [
    # overlap
    (np.array([1, 3, 3, 2, 2, 2], dtype=np.int64),
     np.array([0, 2, 2, 1, 1, 1], dtype=np.int64),
     np.array([0, 2, 2, 1, 1, 1], dtype=np.int64)),

    # overlap with more input labels -> remaining with consecutive
    (np.array([3, 1, 1, 2, 2, 2], dtype=np.uint8),
     np.array([2, 3, 3, 2, 2, 2], dtype=np.uint8),
     np.array([4, 3, 3, 2, 2, 2], dtype=np.uint8)),

    # overlap with more ref labels
    (np.array([3, 1, 1, 2, 2, 2], dtype=np.float64),
     np.array([4, 3, 3, 6, 1, 1], dtype=np.float64),
     np.array([4, 3, 3, 1, 1, 1], dtype=np.float64))
]


testdata_map_mask = [
    # with default fill=0
    (np.array([1, 3, 3, 2], dtype=np.int64),
     np.array([0, 0, 1, 1, 1, 1], dtype=np.bool_),
     {},
     np.array([0, 0, 1, 3, 3, 2], dtype=np.int64),
     None),

    # raises ValueError is integer and fill=nan
    (np.array([1, 3, 3, 2], dtype=np.int64),
     np.array([0, 0, 1, 1, 1, 1], dtype=np.bool_),
     {'fill': np.nan},
     np.array([0, 0, 1, 3, 3, 2], dtype=np.int64),
     ValueError),

    # test default axis=0
    (np.array([[1, 3, 3, 2], [3, 4, 4, 0]], dtype=np.float64),
     np.array([1, 0, 0, 1, 1, 1], dtype=np.bool_),
     {'fill': np.nan},
     np.array([[1, np.nan, np.nan, 3, 3, 2],
               [3, np.nan, np.nan, 4, 4, 0]], dtype=np.float64),
     None),

    # test axis=1
    (np.array([[1, 3, 3, 2], [3, 4, 4, 0]], dtype=np.float64),
     np.array([1, 0, 1], dtype=np.bool_),
     {'fill': np.nan, 'axis': 1},
     np.array([[1, 3, 3, 2],
               [np.nan, np.nan, np.nan, np.nan],
               [3, 4, 4, 0]], dtype=np.float64),
     None),
]


testdata_map_labels = [
    # test defaults
    (np.array([1, 2, 3], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {},
     np.array([2, 2, 3, 3, 1, 1], dtype=np.float64),
     None),

    # test defaults small labels
    (np.array([1, 2, 3], dtype=np.float64),
     np.array([5, 6], dtype=np.int64),
     {},
     np.array([1, 2], dtype=np.float64),
     None),

    # test default fill=0
    (np.array([2, 1, 3], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_)},
     np.array([1, 1, 3, 0, 0, 2], dtype=np.float64),
     None),

    # test default fill=np.nan with int
    (np.array([2, 1, 3], dtype=np.int64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_), 'fill': np.nan},
     np.array([1, 1, 3, 0, 0, 2], dtype=np.int64),
     ValueError),

    # test source_lab
    (np.array([2, 1, 3], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_), 'fill': np.nan,
      'source_lab': np.array([2, 1, 0])},
     np.array([1, 1, 2, np.nan, np.nan, 3], dtype=np.float64),
     None),

    # Source labels in a cyclic permutation
    (np.array([3, 1, 2]),
     np.array([10, 20, 30, 10]),
     {'source_lab': np.array([30, 10, 20])},
     np.array([1, 2, 3, 1]),
     None),

    # Masking out a whole parcel must not shift the remaining values
    (np.array([[1, 4], [2, 5], [3, 6]]),
     np.array([30, 10, 20, 30]),
     {'source_lab': np.array([10, 20, 30]), 'axis': 1, 'mask': 10, 'fill': -1},
     np.array([[3, 6], [-1, -1], [2, 5], [3, 6]]),
     None),

    # test source_lab.size != source_val.size
    (np.array([2, 1, 3], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_), 'fill': np.nan,
      'source_lab': np.array([2, 1])},
     np.array([1, 1, 2, np.nan, np.nan, 3], dtype=np.float64),
     ValueError),

    # test (unique source_lab).size != source_val.size
    (np.array([2, 1, 3], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_), 'fill': np.nan,
      'source_lab': np.array([2, 1, 2])},
     np.array([1, 1, 2, np.nan, np.nan, 3], dtype=np.float64),
     ValueError),

    # test (unique source_lab).size != source_val.size
    pytest.param(np.array([2, 1, 3], dtype=np.float64),
                 np.array([1, 1, 2, 2, 1, 0], dtype=np.int64),
                 {'mask': np.array([1, 1, 1, 0, 0, 1], dtype=np.bool_),
                  'fill': np.nan,
                  'source_lab': np.array([2, 1, 0])},
                 np.array([1, 1, 2, np.nan, np.nan, 1], dtype=np.float64),
                 None,
                 marks=pytest.mark.xfail),
]


testdata_reduce = [
    # test defaults
    (np.array([1, 2, 3, 4, 5, 6], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {},
     np.array([5.5, 1.5, 3.5], dtype=np.float64),
     None),

    # test weights
    (np.array([1, 2, 3, 4, 5, 6], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'weights': np.array([1, 1, 2, 1, 1, 2])},
     np.array([17/3, 1.5, 10/3], dtype=np.float64),
     None),

    # Test target labels
    (np.array([1, 2, 3, 4, 5, 6], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'target_labels': np.array([2, 1, 0])},
     np.array([3.5, 1.5, 5.5], dtype=np.float64),
     None),

    # Test target labels small
    (np.array([1, 2, 3, 4, 5, 6], dtype=np.float64),
     np.array([1, 1, 2, 2, 0, 0], dtype=np.int64),
     {'target_labels': np.array([2, 1])},
     np.array([3.5, 1.5], dtype=np.float64),
     None),

    # Test red_op
    (np.array([1, 2, 2, 5, 5, 6], dtype=np.int64),
     np.array([1, 1, 1, 0, 0, 0], dtype=np.int64),
     {'red_op': 'mode', 'dtype': np.int64},
     np.array([5, 2], dtype=np.int64),
     None),

    # Test default axis=0
    (np.array([[1, 2, 2, 5], [6, 6, 7, 8]], dtype=np.int64),
     np.array([1, 1, 1, 0], dtype=np.int64),
     {'red_op': 'mode', 'dtype': np.int64},
     np.array([[5, 2], [8, 6]], dtype=np.int64),
     None),

    # Test default axis=1
    (np.array([[1, 2, 2, 5], [6, 4, 7, 8], [6, 4, 7, 5]], dtype=np.int64),
     np.array([0, 0, 0], dtype=np.int64),
     {'red_op': 'mode', 'dtype': np.int64, 'axis': 1},
     np.array([[6, 4, 7, 5]], dtype=np.int64),
     None),

    # Test red_op callable
    (np.array([[1, 2, 2, 5], [6, 4, 7, 8], [6, 4, 7, 5]], dtype=np.int64),
     np.array([0, 0, 0], dtype=np.int64),
     {'red_op': lambda x, w: np.mean(x), 'axis': 1},
     np.array([[13/3, 10/3, 16/3, 18/3]], dtype=np.float64),
     None),

]


@parametrize('lab, kwds, out', testdata_consecutive)
def test_consecutive(lab, kwds, out):
    res = parc.relabel_consecutive(lab, **kwds)
    assert np.all(res == out)
    assert res.dtype == out.dtype


@parametrize('lab, kwds, out', testdata_relabel)
def test_relabel(lab, kwds, out):
    res = parc.relabel(lab, **kwds)
    assert np.all(res == out)
    assert res.dtype == out.dtype


@parametrize('lab1, lab2, out', testdata_correspondence)
def test_label_correspondence(lab1, lab2, out):
    res = parc.find_label_correspondence(lab1, lab2)
    assert res == out


@parametrize('lab, ref_lab, out', testdata_overlap)
def test_overlap(lab, ref_lab, out):
    res = parc.relabel_by_overlap(lab, ref_lab)
    assert np.all(res == out)
    assert res.dtype == out.dtype


@parametrize('lab, mask, kwds, out, expects', testdata_map_mask)
def test_map_to_mask(lab, mask, kwds, out, expects):
    if expects:
        with pytest.raises(expects):
            parc.map_to_mask(lab, mask, **kwds)
    else:
        res = parc.map_to_mask(lab, mask, **kwds)
        assert np.all((res == out) | (np.isnan(out) & np.isnan(out)))
        assert res.dtype == out.dtype
        assert res.shape == out.shape


@parametrize('source_lab, target_lab, kwds, out, expects', testdata_map_labels)
def test_map_to_labels(source_lab, target_lab, kwds, out, expects):
    if expects:
        with pytest.raises(expects):
            parc.map_to_labels(source_lab, target_lab, **kwds)
    else:
        res = parc.map_to_labels(source_lab, target_lab, **kwds)
        assert np.all((res == out) | (np.isnan(out) & np.isnan(out)))
        assert res.dtype == out.dtype


@parametrize('values, labels, kwds, out, expects', testdata_reduce)
def test_reduce(values, labels, kwds, out, expects):
    if expects:
        with pytest.raises(expects):
            parc.reduce_by_labels(values, labels, **kwds)
    else:
        res = parc.reduce_by_labels(values, labels, **kwds)
        assert np.allclose(res, out)
        assert res.dtype == out.dtype
        assert res.shape == out.shape
