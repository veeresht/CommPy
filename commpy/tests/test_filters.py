# Authors: CommPy contributors
# License: BSD 3-Clause

from numpy.testing import assert_allclose

from commpy.filters import gaussianfilter


def test_gaussianfilter_symbol_period():
    # Both grids have eight samples per symbol.
    t, h = gaussianfilter(8, 0.5, Ts=1.0, Fs=8)
    t_fast, h_fast = gaussianfilter(8, 0.5, Ts=0.5, Fs=16)

    assert_allclose(t_fast, t / 2)
    assert_allclose(h_fast, h)
