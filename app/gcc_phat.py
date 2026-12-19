"""GCC-PHAT time-delay and azimuth estimation for the 4-mic rectangular array.

Generalized Cross-Correlation with Phase Transform (GCC-PHAT) estimates
the time delay between two signals more robustly than plain
cross-correlation in noisy/reverberant conditions, by normalizing the
cross-power spectrum to unit magnitude (keeping only phase) before the
inverse FFT.

This array's mic spacing is tiny (2.15cm left-right, 2cm front-back - see
MIC_WIDTH_M / MIC_DEPTH_M), so the maximum possible inter-mic delay is
only ~63 microseconds - far too coarse for a usable angle at any of this
project's capture rates without interpolation, so gcc_phat() upsamples
the correlation by INTERP_FACTOR before locating the peak, giving
sub-sample delay resolution.

Only azimuth (bearing) is estimated here - NOT distance. TDOA-based
ranging needs the array aperture to be a meaningful fraction of the
distance to the source (near-field geometry); at this spacing that's
only true for sources within a few centimetres of the array, so any
"distance" this math could produce would be noise, not a measurement. Use
the onboard VL53L1X for real distance instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.protocol import MIC_LABELS

SPEED_OF_SOUND_M_S = 343.0
MIC_WIDTH_M = 0.04  # left-right spacing: FL-FR and RL-RR
MIC_DEPTH_M = 0.04  # front-back spacing: FL-RL and FR-RR
INTERP_FACTOR = 16  # upsampling factor for sub-sample TDOA resolution

# PHAT gives every FFT bin the same weight, so bins that hold only mic noise
# (no coherent sound) vote exactly as loudly as bins that hold the source.
# Setting PHAT_BAND_HZ = (low, high) zeroes all bins outside that band before
# the inverse FFT (still phase-only inside it). None = full band (the old
# behaviour). The ~2 cm spacing also aliases above ~8 kHz, so the upper
# bins can only add false peaks.
PHAT_BAND_HZ: tuple[float, float] | None = (300.0, 3000.0)

MIC_LABELS_BY_CHANNEL: dict[int, str] = dict(enumerate(MIC_LABELS))

# Channels left OUT of every direction estimate (GCC-PHAT fit, SRP-PHAT scan,
# power vector, doa.py). They are still captured, saved and plotted. RL (3) is
# out because its measured delay (~+95us late vs FL, independent of source
# direction, frequency-dependent) and level (4-16 dB low) show a fault at that
# mic, not geometry. Set to frozenset() to use all four mics again.
EXCLUDED_CHANNELS: frozenset[int] = frozenset({3})

# Mic positions (metres) relative to the array centre, in the same
# FL/FR/RL/RR channel order used everywhere else (app/protocol.py
# MIC_LABELS). x/y are array-local axes (not compass directions):
# +x = right (toward FR/RR), +y = front (toward FL/FR). This is a
# rectangle, not a square - FL-FR/RL-RR (width) and FL-RL/FR-RR (depth)
# are genuinely different measured distances, confirmed against the
# physical board.
_HALF_WIDTH = MIC_WIDTH_M / 2.0
_HALF_DEPTH = MIC_DEPTH_M / 2.0
MIC_POSITIONS_M: dict[int, tuple[float, float]] = {
    0: (-_HALF_WIDTH, _HALF_DEPTH),  # FL
    1: (_HALF_WIDTH, _HALF_DEPTH),  # FR
    2: (_HALF_WIDTH, -_HALF_DEPTH),  # RR
    3: (-_HALF_WIDTH, -_HALF_DEPTH),  # RL
}


@dataclass
class PairResult:
    """GCC-PHAT result for one (channel, reference) mic pair."""

    channel: int
    tau_seconds: float
    lags_seconds: np.ndarray
    correlation: np.ndarray
    confidence: float  # peak height / curve's std-dev - see RELIABLE_CONFIDENCE_THRESHOLD
    reliable: bool
    excluded: bool = False  # still computed/plotted, but not used in the direction fit


@dataclass
class GccPhatResult:
    azimuth_deg: float  # array-local, [0, 360): 0=front/+y, 90=right/+x, clockwise
    reference_channel: int
    pairs: list[PairResult]

    @property
    def reliable_pair_count(self) -> int:
        return sum(1 for pair in self.pairs if pair.reliable)


# Confidence (peak height / background std-dev, i.e. how much the peak
# stands out from the curve's general fluctuation) is assessed over a
# fixed window WIDER than the physically-valid search window above -
# that window can be as narrow as ~15 samples for this array's tightest
# pairs, too few to get a statistically meaningful peak-vs-background
# read. 10ms is still tiny relative to real audio content but gives
# ~300+ samples of background to compare against at typical capture
# rates.
CONFIDENCE_WINDOW_SECONDS = 0.01

# Calibrated against synthetic signals (see the project's validation
# notes - not shipped as an automated test here, there's no CI in this
# repo): genuinely coherent pairs consistently scored ~10 at this window
# size and capture duration, while pairs given fully independent noise
# (no shared signal at all) scored 2.3-4.1. 6.0 sits with real margin on
# both sides.
RELIABLE_CONFIDENCE_THRESHOLD = 6.0

# How far past the pair's physical max delay (distance / c) a peak may sit
# and still count, to allow for interpolation and estimation error.
PHYSICAL_TAU_MARGIN = 1.15


def gcc_phat(
    sig: np.ndarray, ref: np.ndarray, fs: float, max_tau: float | None = None, interp: int = INTERP_FACTOR
) -> tuple[float, np.ndarray, int, float]:
    """Estimate the time delay of `sig` relative to `ref` via GCC-PHAT.

    Returns (tau_seconds, correlation, max_shift, confidence). Positive
    tau means `sig` arrived later than `ref` (i.e. sig lags ref).
    `correlation` is indexed by lag from -max_shift to +max_shift
    (interpolated samples). `confidence` is the picked peak's height over the
    spread of a wider window - see CONFIDENCE_WINDOW_SECONDS.

    Only the correlation's POSITIVE peak is searched - a real coherent
    pair shows constructive phase alignment (a positive hump) at its true
    delay, so a large negative excursion elsewhere in the curve is noise,
    not a valid alternate answer, and shouldn't be picked over a positive
    peak just for having larger magnitude.
    """
    n = sig.shape[0] + ref.shape[0]
    sig_fft = np.fft.rfft(sig, n=n)
    ref_fft = np.fft.rfft(ref, n=n)
    cross = sig_fft * np.conj(ref_fft)
    magnitude = np.abs(cross)
    magnitude[magnitude == 0] = 1e-15
    cross /= magnitude  # phase transform: keep only phase information
    if PHAT_BAND_HZ is not None and PHAT_BAND_HZ[0] < min(PHAT_BAND_HZ[1], 0.45 * fs):
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        cross[(freqs < PHAT_BAND_HZ[0]) | (freqs > min(PHAT_BAND_HZ[1], 0.45 * fs))] = 0.0

    cc_full = np.fft.irfft(cross, n=interp * n)
    full_max_shift = interp * n // 2

    confidence_shift = min(int(interp * fs * CONFIDENCE_WINDOW_SECONDS), full_max_shift)
    confidence_window = np.concatenate((cc_full[-confidence_shift:], cc_full[: confidence_shift + 1]))
    background_std = float(np.std(confidence_window))
    max_shift = full_max_shift
    if max_tau is not None:
        max_shift = min(int(interp * fs * max_tau), full_max_shift)
    cc = np.concatenate((cc_full[-max_shift:], cc_full[: max_shift + 1]))
    shift = int(np.argmax(cc)) - max_shift
    tau = shift / float(interp * fs)
    # Score the peak that was actually picked, not the tallest one anywhere in
    # the wider window (an echo there must not vouch for this delay).
    confidence = float(cc[shift + max_shift]) / background_std if background_std > 0 else 0.0
    return tau, cc, max_shift, confidence


def analyze(
    channels: dict[int, np.ndarray], sample_rate: float, reference_channel: int = 0, interp: int = INTERP_FACTOR
) -> GccPhatResult:
    """Full GCC-PHAT + least-squares DOA analysis, keeping the per-pair
    correlation curves (for plotting) alongside the final azimuth.

    Plane-wave (far-field) model: a wavefront from direction unit vector u
    reaches mic i at t_i = t_ref - (r_i - r_ref)*u/c (mics displaced
    toward the source hear it sooner), so tau_i := t_i - t_ref satisfies
    (r_i - r_ref)*u = -c*tau_i. With >= 2 non-reference mics this is a
    small overdetermined linear system in u = [cos(az), sin(az)], solved
    by least squares; the raw solution needn't be unit length (a
    plane-wave fit to noisy real data usually isn't exactly), so only its
    direction (via atan2) is used, not its magnitude.
    """
    ref_signal = channels[reference_channel]
    ref_pos = np.array(MIC_POSITIONS_M[reference_channel])

    pairs: list[PairResult] = []
    for channel, signal in channels.items():
        if channel == reference_channel:
            continue
        # Bound the search window to THIS pair's actual max possible
        # delay (its real distance apart / c), not a single generous
        # bound shared by every pair - an edge pair (e.g. FL-RL) can
        # never show a delay anywhere near what a diagonal pair
        # (FL-RR) could, and letting it search that wide window risks
        # locking onto a physically-impossible noise peak instead of
        # correctly reporting "no usable peak in my real range."
        pair_distance = float(np.linalg.norm(np.array(MIC_POSITIONS_M[channel]) - ref_pos))
        max_tau = pair_distance / SPEED_OF_SOUND_M_S * 1.5  # 1.5x margin for interpolation/estimation slop
        tau, cc, max_shift, confidence = gcc_phat(signal, ref_signal, sample_rate, max_tau=max_tau, interp=interp)
        lags = np.arange(-max_shift, max_shift + 1) / (interp * sample_rate)
        # A sharp peak is not enough: it must also be a delay sound can
        # physically produce across this pair. A peak beyond that (typically
        # pinned at the window edge) means the two channels are not sampled
        # in step - an I2S timing error, not geometry.
        physical = abs(tau) <= pair_distance / SPEED_OF_SOUND_M_S * PHYSICAL_TAU_MARGIN
        excluded = channel in EXCLUDED_CHANNELS
        reliable = confidence >= RELIABLE_CONFIDENCE_THRESHOLD and physical and not excluded

        pairs.append(
            PairResult(
                channel=channel,
                tau_seconds=tau,
                lags_seconds=lags,
                correlation=cc,
                confidence=confidence,
                reliable=reliable,
                excluded=excluded,
            )
        )

    # Fit using only pairs with a genuine positive peak (see
    # RELIABLE_CONFIDENCE_THRESHOLD); an unreliable pair's "delay" is
    # noise and would corrupt the fit rather than inform it. If fewer
    # than 2 pairs are reliable there isn't enough independent
    # information for a 2D direction fit, so fall back to using
    # everything available rather than refusing to answer outright -
    # the resulting azimuth just isn't trustworthy in that case (callers
    # should check reliable_pair_count).
    candidates = [pair for pair in pairs if not pair.excluded]
    fit_pairs = [pair for pair in candidates if pair.reliable]
    if len(fit_pairs) < 2:
        fit_pairs = candidates

    position_deltas = [np.array(MIC_POSITIONS_M[pair.channel]) - ref_pos for pair in fit_pairs]
    scaled_taus = [-pair.tau_seconds * SPEED_OF_SOUND_M_S for pair in fit_pairs]
    design_matrix = np.array(position_deltas)  # shape (n_pairs, 2)
    target = np.array(scaled_taus)  # shape (n_pairs,)
    direction, *_ = np.linalg.lstsq(design_matrix, target, rcond=None)
    # direction is [right-component, front-component] (same x/y basis as
    # MIC_POSITIONS_M). Compass-style bearing (0=front, 90=right,
    # measured clockwise) is atan2(right, front), NOT the textbook
    # atan2(y, x) = atan2(front, right) - that would put right at 0 and
    # front at 90, silently mislabeling every result by 90 degrees. Caught
    # by testing against directly-constructed physical directions rather
    # than a self-consistent cos/sin-parameterized round trip, which
    # can't detect this kind of labeling swap.
    azimuth_deg = wrap_360(float(np.degrees(np.arctan2(direction[0], direction[1]))))

    return GccPhatResult(azimuth_deg=azimuth_deg, reference_channel=reference_channel, pairs=pairs)


def analyze_all_pairs(
    channels: dict[int, np.ndarray], sample_rate: float, interp: int = INTERP_FACTOR
) -> list[tuple[int, PairResult]]:
    """GCC-PHAT for EVERY mic pair (a, b), a < b, as (a, PairResult(channel=b)):
    tau > 0 means b hears it after a. For plotting/diagnosis only - the direction
    fit in analyze() still uses just the pairs against the reference mic. A pair
    touching a mic in EXCLUDED_CHANNELS is flagged `excluded` (and never reliable)."""
    out: list[tuple[int, PairResult]] = []
    ids = sorted(channels)
    for idx, a in enumerate(ids):
        for b in ids[idx + 1 :]:
            distance = float(np.linalg.norm(np.array(MIC_POSITIONS_M[b]) - np.array(MIC_POSITIONS_M[a])))
            max_tau = distance / SPEED_OF_SOUND_M_S * 1.5
            tau, cc, max_shift, confidence = gcc_phat(channels[b], channels[a], sample_rate, max_tau=max_tau, interp=interp)
            lags = np.arange(-max_shift, max_shift + 1) / (interp * sample_rate)
            physical = abs(tau) <= distance / SPEED_OF_SOUND_M_S * PHYSICAL_TAU_MARGIN
            excluded = a in EXCLUDED_CHANNELS or b in EXCLUDED_CHANNELS
            reliable = confidence >= RELIABLE_CONFIDENCE_THRESHOLD and physical and not excluded
            out.append((a, PairResult(b, tau, lags, cc, confidence, reliable, excluded)))
    return out


def estimate_azimuth_deg(channels: dict[int, np.ndarray], sample_rate: float, reference_channel: int = 0) -> float:
    """Convenience wrapper around analyze() for callers that just want the angle."""
    return analyze(channels, sample_rate, reference_channel).azimuth_deg


def analyze_segments(
    channels: dict[int, np.ndarray],
    sample_rate: float,
    segment_seconds: float = 2.0,
    reference_channel: int = 0,
) -> list[GccPhatResult]:
    """Splits a longer capture into consecutive segments and runs analyze()
    independently on each - e.g. 5 estimates of 2s each from a 10s GCC-PHAT
    capture, rather than one estimate blended over the whole thing. Useful
    for eyeballing consistency across estimates (a moving source, or a
    hardware sync issue affecting some segments and not others, shows up
    as estimates that disagree). Any leftover partial segment shorter than
    segment_seconds at the end is dropped, not padded or included short.
    """
    segment_samples = int(segment_seconds * sample_rate)
    total_samples = min(len(signal) for signal in channels.values())
    num_segments = total_samples // segment_samples

    results = []
    for i in range(num_segments):
        start = i * segment_samples
        end = start + segment_samples
        segment_channels = {channel: signal[start:end] for channel, signal in channels.items()}
        results.append(analyze(segment_channels, sample_rate, reference_channel))
    return results


def wrap_360(angle_deg: float) -> float:
    """Wrap an angle to [0, 360) - the output convention for every azimuth
    (0=front, 90=right, 180=rear, 270=left)."""
    wrapped = float(angle_deg) % 360.0
    # A tiny negative input (e.g. -1e-15) wraps to exactly 360.0 in floating point.
    return 0.0 if wrapped >= 360.0 else wrapped


def circular_mean_deg(azimuths_deg: list[float]) -> float:
    """Mean of a list of angles (degrees), in [0, 360) - a plain arithmetic
    mean breaks at the wraparound (e.g. mean of 359 and 1 should be 0, not
    180), so this averages the unit vectors instead."""
    radians = np.radians(azimuths_deg)
    return wrap_360(np.degrees(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))))
