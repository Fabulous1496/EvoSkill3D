import numpy as np
import pytest
from three_d_rsi.numeric_evaluator import ExactSurface, LegacyExactSurface, closest_triangles


@pytest.mark.parametrize('scale', [1e-6, .01, 1., 1e4, 1e8])
def test_bvh_matches_exhaustive_triangles(scale):
    rng = np.random.default_rng(123)
    v = rng.normal(size=(192, 3))*scale
    f = np.arange(len(v)).reshape(-1, 3)
    points = rng.normal(size=(47, 3))*scale*4
    closest, distance, ids = ExactSurface(v, f).nearest(points)
    all_points = closest_triangles(np.tile(v[f], (len(points), 1, 1)), np.repeat(points, len(f), axis=0)).reshape(len(points), len(f), 3)
    d2 = np.sum((all_points-points[:, None, :])**2, axis=2)
    expected = np.argmin(d2, axis=1)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(closest, all_points[np.arange(len(points)), expected], rtol=1e-13, atol=scale*1e-13)
    np.testing.assert_allclose(distance, np.sqrt(d2[np.arange(len(points)), expected]), rtol=1e-13, atol=scale*1e-13)


def test_ties_degeneracy_and_unreferenced_vertices_preserve_legacy():
    v = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.], [99.,99.,99.]])
    f = np.array([[0,1,2], [1,3,2], [0,1,2], [0,0,0], [0,1,1]])
    points = np.array([[.2,.2,0.], [.5,.5,1.], [0.,0.,2.], [1.,0.,0.], [99.,99.,99.]])
    expected = LegacyExactSurface(v, f).nearest(points)
    actual = ExactSurface(v, f).nearest(points)
    for x,y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)
    empty = ExactSurface(v, f).nearest(np.empty((0,3)))
    assert [a.shape for a in empty] == [(0,3), (0,), (0,)]
    point_only = ExactSurface(v, f).nearest(points,preserve_face=False)
    np.testing.assert_array_equal(point_only[0], expected[0])
    np.testing.assert_array_equal(point_only[1], expected[1])
    distance_only = ExactSurface(v, f).nearest(points,preserve_face=False,preserve_point=False)
    np.testing.assert_array_equal(distance_only[1], expected[1])


def test_long_triangles_and_distant_queries():
    rng = np.random.default_rng(931)
    v = rng.normal(size=(300,3))*[10000, .001, 1]
    f = np.arange(len(v)).reshape(-1,3)
    points = rng.normal(size=(129,3))*[1, 100, 1]
    old = LegacyExactSurface(v,f).nearest(points)
    new = ExactSurface(v,f).nearest(points)
    np.testing.assert_allclose(new[0], old[0], rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(new[1], old[1], rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(new[2],old[2])
