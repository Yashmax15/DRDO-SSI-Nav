"""doa.py - one capture -> one bearing, using the estimator from gcc_phat_6pair_sim.py (all 6 mic pairs, 16x
interpolation, no filter, least squares) with the REAL board geometry from app/gcc_phat.py.

Angle convention (unchanged from the mic code): array-local, 0 = front, 90 = RIGHT, clockwise.
"""
import itertools

import numpy as np

from app.gcc_phat import EXCLUDED_CHANNELS, MIC_POSITIONS_M, SPEED_OF_SOUND_M_S, gcc_phat, wrap_360
from app.tdoa_session import check_capture, check_timing

MIN_SECONDS = 0.2


class BadCapture(Exception):
    pass


def estimate_deg(arrays, sample_rate):
    A, b = [], []
    used = [c for c in range(4) if c not in EXCLUDED_CHANNELS]
    for j, i in itertools.combinations(used, 2):
        delta = np.array(MIC_POSITIONS_M[i]) - np.array(MIC_POSITIONS_M[j])
        tau = gcc_phat(arrays[i], arrays[j], sample_rate,
                       max_tau=1.5 * np.linalg.norm(delta) / SPEED_OF_SOUND_M_S)[0]
        A.append(delta)
        b.append(-tau * SPEED_OF_SOUND_M_S)
    u = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return wrap_360(float(np.degrees(np.arctan2(u[0], u[1]))))


def bearing_from_capture(arrays, sample_rate, strict_timing=False):
    """Returns (doa_deg, warnings). Raises BadCapture when the audio cannot be trusted."""
    if set(arrays) != {0, 1, 2, 3}:
        raise BadCapture(f"need 4 channels, got {sorted(arrays)}")
    n = min(len(a) for a in arrays.values())
    if n < MIN_SECONDS * sample_rate:
        raise BadCapture(f"capture too short ({n / sample_rate:.2f} s)")
    arrays = {c: a[:n] - np.mean(a[:n]) for c, a in arrays.items()}
    health = check_capture(arrays).warnings
    if any("silent" in w or "no data" in w for w in health):
        raise BadCapture("; ".join(health))
    timing = check_timing(arrays, sample_rate)
    if timing and strict_timing:
        raise BadCapture("; ".join(timing))
    return estimate_deg(arrays, sample_rate), health + timing
