import numpy as np

from eta_prototype.geospatial import haversine_metres


def test_haversine_is_zero_for_same_point():
    assert float(haversine_metres(-74.0, 40.7, -74.0, 40.7)) == 0.0


def test_haversine_is_vectorised_and_symmetric():
    forward = haversine_metres(np.array([-74.0]), np.array([40.7]), np.array([-73.9]), np.array([40.8]))
    reverse = haversine_metres(np.array([-73.9]), np.array([40.8]), np.array([-74.0]), np.array([40.7]))
    assert forward.shape == (1,)
    assert np.allclose(forward, reverse)
    assert 13_000 < forward[0] < 15_000
