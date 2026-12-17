# Authors: CommPy contributors
# License: BSD 3-Clause

import numpy as np
from numpy.testing import assert_allclose

from commpy.filters import rrcosfilter


def test_rrcosfilter_removable_singularities_with_rounded_sample_times():
    # +/- 5 / 3 are mathematically singular but the separately calculated
    # sample times and singularity locations do not compare equal.
    t, h = rrcosfilter(400, 0.15, 1.0, 3.0)
    assert_allclose(t[[195, 205]], [-5.0 / 3, 5.0 / 3])
    assert_allclose(h[[195, 205]], [-0.1310619787137953] * 2, rtol=0, atol=1e-14)

    amplitude = np.abs(np.fft.rfft(h, n=32768))
    f = np.fft.rfftfreq(32768, d=1.0 / 3)
    stopband = amplitude[(f >= 0.7) & (f <= 1.3)]
    assert stopband.max() / amplitude[0] < 1e-3


def test_rrcosfilter_zero_rolloff_is_sinc():
    ts = 0.7
    t, h = rrcosfilter(45, 0.0, ts, 9.0)
    assert_allclose(h, np.sinc(t / ts), rtol=0, atol=1e-15)
