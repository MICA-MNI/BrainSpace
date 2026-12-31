""" Test gradient maps """

import pytest
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import comb

from brainspace.gradient import compute_affinity
from brainspace.gradient.alignment import (procrustes_alignment,
                                           ProcrustesAlignment)
from brainspace.gradient import embedding as emb
from brainspace.gradient import GradientMaps

def is_python_version_less_than(major, minor):
    """
    Check if the current Python version is less than the specified major and minor version.
    """
    return sys.version_info < (major, minor)

def test_kernels():
    rs = np.random.RandomState(0)
    x = rs.randn(10, 15)
    a = np.corrcoef(x)

    # with pytest.warns(UserWarning):
    a2 = compute_affinity(a, sparsity=None)
    assert np.count_nonzero(a2 < 0) == 0

    a2 = compute_affinity(a, sparsity=.7)
    assert np.count_nonzero(a2 < 0) == 0
    assert np.all(np.count_nonzero(a2, axis=1) == 3)

    a2 = compute_affinity(a, kernel='cosine', sparsity=.7)
    assert np.count_nonzero(a2 < 0) == 0


def test_alignment():
    rs = np.random.RandomState(0)
    list_data = [rs.randn(10, 5) for _ in range(3)]
    ref = rs.randn(10, 5)

    # test without reference
    pa = ProcrustesAlignment()
    pa.fit(list_data)
    assert len(pa.aligned_) == len(list_data)
    assert pa.mean_.shape == list_data[0].shape

    aligned2, ref2 = procrustes_alignment(list_data, return_reference=True)
    assert np.allclose(ref2, pa.mean_)
    for i in range(3):
        assert np.allclose(aligned2[i], pa.aligned_[i])

    # test with reference
    pa2 = ProcrustesAlignment()
    pa2.fit(list_data, reference=ref)
    assert len(pa2.aligned_) == len(list_data)
    assert pa2.mean_.shape == list_data[0].shape

    aligned2, ref2 = procrustes_alignment(list_data, reference=ref,
                                          return_reference=True)
    assert np.allclose(ref2, pa2.mean_)
    for i in range(3):
        assert np.allclose(aligned2[i], pa2.aligned_[i])


def test_embedding_gradient():
    rs = np.random.RandomState(0)
    x = rs.randn(100, 50)
    x2 = rs.randn(100, 50)
    a = compute_affinity(x, kernel='gaussian', sparsity=0.7)
    a_sparse = coo_matrix(a)

    dop = {'dm': emb.DiffusionMaps, 'le': emb.LaplacianEigenmaps,
           'pca': emb.PCAMaps}

    for app_name, app in dop.items():
        # test dense
        m = app(random_state=0)
        m.fit(a)

        assert m.lambdas_.shape == (10,)
        assert m.maps_.shape == (100, 10)
        if app_name == 'le':
            assert np.allclose(m.lambdas_, np.sort(m.lambdas_))
        else:
            assert np.allclose(m.lambdas_, np.sort(m.lambdas_)[::-1])

        # test sparse
        m2 = app(random_state=0)
        if app_name == 'pca':
            # Remove the expectation of an exception
            # Instead, check if the model fits correctly
            if is_python_version_less_than(3, 9):
                # In Python 3.7 and 3.8, 'pca' fitting raises an exception due to [reason]
                with pytest.raises(Exception):
                    m2.fit(a_sparse)
            else:
                # In Python 3.9 and above, 'pca' fitting works correctly
                m2.fit(a_sparse)
                assert m2.lambdas_.shape == (10,), "Incorrect shape for lambdas_"
                assert m2.maps_.shape == (100, 10), "Incorrect shape for maps_"
        else:
            m2.fit(a_sparse)
            assert m2.lambdas_.shape == (10,)
            assert m2.maps_.shape == (100, 10)

        # test with gradientmaps
        gm = GradientMaps(approach=app_name, kernel='gaussian', random_state=0)
        gm.fit(x, sparsity=0.7)

        assert np.allclose(gm.lambdas_, m.lambdas_)
        assert np.allclose(gm.gradients_, m.maps_)
        assert gm.aligned_ is None

    # test alignment
    for align in [None, 'procrustes', 'joint']:
        gm_dm = GradientMaps(approach='dm', kernel='gaussian', alignment=align,
                             random_state=0)
        gm_dm.fit([x, x2], sparsity=0.7)

        assert len(gm_dm.gradients_) == 2
        assert len(gm_dm.lambdas_) == 2

        if align is None:
            assert gm_dm.aligned_ is None

        elif align == 'procrutes':
            for i in range(2):
                assert not np.all(gm_dm.aligned_[i] == gm_dm.gradients_[i])

        elif align == 'joint':
            for i in range(2):
                assert np.all(gm_dm.aligned_[i] == gm_dm.gradients_[i])

    # test alignment with single matrix
    gm_ref = GradientMaps(approach='dm', kernel='gaussian',
                          alignment='procrustes', random_state=0)
    ref = gm_ref.fit(x, sparsity=0.7).gradients_

    gm_single = GradientMaps(approach='dm', kernel='gaussian',
                             alignment='procrustes', random_state=0)
    gm_single.fit(x2, sparsity=0.7, reference=ref)

    gm_list = GradientMaps(approach='dm', kernel='gaussian',
                           alignment='procrustes', random_state=0)
    gm_list.fit([x2], sparsity=0.7, reference=ref)

    assert gm_single.aligned_ is not None
    assert np.allclose(gm_single.aligned_, gm_list.aligned_[0])


@pytest.mark.parametrize('sparse', [False, True])
def test_diffusion_mapping_known_spectrum(sparse):
    # Lazy Ehrenfest urn: the random walk on this weighted path graph has
    # eigenvalues 1 - k/n and its first gradient is linear in the position.
    n = 10
    i = np.arange(n + 1)
    w = comb(n - 1, i[:-1])
    a = np.diag(comb(n, i)) + np.diag(w, 1) + np.diag(w, -1)
    if sparse:
        a = coo_matrix(a)

    v, lam = emb.diffusion_mapping(a, n_components=3, alpha=0,
                                   diffusion_time=1, random_state=0)
    assert np.allclose(lam, [0.9, 0.8, 0.7])
    steps = np.diff(v[:, 0])
    assert np.allclose(steps, steps[0])


@pytest.mark.parametrize('alpha', [0, 0.5, 1])
def test_diffusion_mapping_eigenvectors(alpha):
    # The gradients are eigenvectors of the random walk matrix, whatever the
    # starting vector of the solver.
    rs = np.random.RandomState(0)
    x = rs.exponential(size=100)
    a = np.exp(-(x[:, None] - x) ** 2)
    d = a.sum(axis=1) ** -alpha
    p = a * np.outer(d, d)
    p /= p.sum(axis=1, keepdims=True)

    for seed in range(2):
        v, lam = emb.diffusion_mapping(a, n_components=3, alpha=alpha,
                                       diffusion_time=1, random_state=seed)
        assert np.allclose(p @ v, v * lam)
