"""Error bars for medians over seeds, used by every figure: the standard error of the median estimated from the median
absolute deviation (MAD), se = 1.2533 * 1.4826 * MAD / sqrt(n). 1.4826 * MAD estimates the standard deviation of a
normal distribution, and 1.2533 = sqrt(pi/2) converts the standard error of the mean to that of the median. Unlike a
resampled standard deviation it ignores runs stuck at very large KL as long as they are fewer than half the seeds.
For Delta S = median(a) - median(b) of two independent sets of seeds, the two standard errors add in quadrature."""
import numpy as np


def median_se(v, axis=-1):
    """median and its robust standard error along axis (seeds)"""
    v = np.asarray(v, dtype=float)
    m = np.median(v, axis=axis)
    mad = np.median(np.abs(v - np.expand_dims(m, axis)), axis=axis)
    return m, 1.2533 * 1.4826 * mad / np.sqrt(v.shape[axis])


def diff_se(a, b, axis=-1):
    """median(a) - median(b) and its standard error, a and b independent"""
    ma, sa = median_se(a, axis); mb, sb = median_se(b, axis)
    return ma - mb, np.sqrt(sa ** 2 + sb ** 2)
