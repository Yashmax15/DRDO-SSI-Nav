"""SRP-PHAT (Steered Response Power - Phase Transform) azimuth estimation.

This is an alternative to the pairwise-TDOA-then-least-squares approach in
app/gcc_phat.py, built to handle the same array's real failure mode better:
a candidate direction is scored by summing every mic pair's PHAT-normalized
cross-correlation evaluated at that direction's theoretically-predicted
delay, rather than first picking one "best" delay per pair and fitting an
angle from those picks. A pair with a noisy or unclear correlation (in
practice, cross I2S-bus pairs on this hardware) just contributes a smaller,
blurrier value at every candidate angle instead of needing to be excluded
outright - so the estimate degrades gracefully instead of breaking when one
pair has no usable peak.

Same plane-wave/far-field model, mic geometry, and sign convention as
app/gcc_phat.py: for direction unit vector u = [cos(az), sin(az)] (array-
local axes, 0=front/+y, 90=right/+x), the predicted delay at mic i relative
to the reference mic is tau_i = -(pos_i - pos_ref).u / c.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.gcc_phat import EXCLUDED_CHANNELS, INTERP_FACTOR, MIC_POSITIONS_M, SPEED_OF_SOUND_M_S, gcc_phat, wrap_360

ANGLE_STEP_DEG = 1.0


@dataclass
class SrpPhatResult:
    azimuth_deg: float  # array-local, [0, 360): 0=front/+y, 90=right/+x, clockwise
    angles_deg: np.ndarray
    power: np.ndarray  # steered response power at each angle in angles_deg
    reference_channel: int

    @property
    def dominance(self) -> float:
        """Peak power over mean power - how sharply the SRP curve peaks at
        its chosen angle vs. being nearly flat (no real dominant
        direction). Not the same statistic as app.gcc_phat's per-pair
        confidence score, but serves the same purpose: a way to tell a
        genuine result apart from noise."""
        mean_power = float(np.mean(self.power))
        return float(np.max(self.power)) / mean_power if mean_power > 0 else 0.0


def analyze(
    channels: dict[int, np.ndarray],
    sample_rate: float,
    reference_channel: int = 0,
    angle_step_deg: float = ANGLE_STEP_DEG,
    interp: int = INTERP_FACTOR,
    all_pairs: bool = True,
) -> SrpPhatResult:
    """Steered-response-power scan over azimuth.

    all_pairs=True (default) sums all 6 mic pairs. The older reference-only
    mode (all_pairs=False: just FL-FR, FL-RL, FL-RR) never looked at RL-RR,
    and left the three pairs that all share FL carrying the same noise
    from that one mic. With only two baselines per axis, every pair counts:
    RL-RR and FR-RR are independent measurements of the same geometry.
    """
    # Shared search window wide enough for the array's largest possible
    # separation (the diagonal), so every pair's correlation curve
    # covers the full delay range any candidate angle could predict for
    # it - a per-pair window sized to that pair's own max delay (as used
    # in app.gcc_phat.analyze() for TDOA peak-picking) would clip the
    # curve before we could look up a steering delay near another pair's
    # larger physical limit.
    # Mics in EXCLUDED_CHANNELS (app.gcc_phat) take no part in the scan.
    ids = sorted(ch for ch in channels if ch not in EXCLUDED_CHANNELS)
    positions = {ch: np.array(MIC_POSITIONS_M[ch]) for ch in ids}
    if all_pairs:
        pair_ids = [(i, j) for a_idx, i in enumerate(ids) for j in ids[a_idx + 1 :]]
    else:
        pair_ids = [(reference_channel, ch) for ch in ids if ch != reference_channel]

    max_distance = max(float(np.linalg.norm(positions[j] - positions[i])) for i, j in pair_ids)
    max_tau = max_distance / SPEED_OF_SOUND_M_S * 1.2

    pair_curves = []
    for i, j in pair_ids:
        # tau = how much later channel j hears it than channel i.
        _, cc, max_shift, _ = gcc_phat(channels[j], channels[i], sample_rate, max_tau=max_tau, interp=interp)
        lags = np.arange(-max_shift, max_shift + 1) / (interp * sample_rate)
        pair_curves.append((lags, cc, positions[j] - positions[i]))

    # Same set of candidate angles as -180..180, laid out 0..360 so the scan
    # plot's x-axis matches the [0, 360) azimuth it marks.
    angles_deg = np.arange(0.0, 360.0, angle_step_deg)
    angles_rad = np.radians(angles_deg)
    power = np.zeros_like(angles_rad)
    for lags, cc, pos_delta in pair_curves:
        # Compass-style bearing (0=front, 90=right, clockwise): the unit
        # vector's right-component is sin(bearing), front-component is
        # cos(bearing) - see the matching note in app.gcc_phat.analyze().
        predicted_tau = -(pos_delta[0] * np.sin(angles_rad) + pos_delta[1] * np.cos(angles_rad)) / SPEED_OF_SOUND_M_S
        power += np.interp(predicted_tau, lags, cc)

    peak_index = int(np.argmax(power))
    azimuth_deg = wrap_360(float(angles_deg[peak_index]))

    return SrpPhatResult(
        azimuth_deg=azimuth_deg, angles_deg=angles_deg, power=power, reference_channel=reference_channel
    )


def analyze_segments(
    channels: dict[int, np.ndarray],
    sample_rate: float,
    segment_seconds: float = 2.0,
    reference_channel: int = 0,
    angle_step_deg: float = ANGLE_STEP_DEG,
) -> list[SrpPhatResult]:
    """Same segmenting behaviour as app.gcc_phat.analyze_segments() - one
    independent SRP-PHAT estimate per consecutive segment, so the two
    methods' outputs line up segment-for-segment for direct comparison."""
    segment_samples = int(segment_seconds * sample_rate)
    total_samples = min(len(signal) for signal in channels.values())
    num_segments = total_samples // segment_samples

    results = []
    for i in range(num_segments):
        start = i * segment_samples
        end = start + segment_samples
        segment_channels = {channel: signal[start:end] for channel, signal in channels.items()}
        results.append(analyze(segment_channels, sample_rate, reference_channel, angle_step_deg))
    return results
