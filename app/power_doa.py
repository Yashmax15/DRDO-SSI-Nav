"""Level-based ("power vector") direction estimate, and its fusion with SRP-PHAT.

TDOA (app/gcc_phat.py, app/srp_phat.py) uses only the TIMING of the sound at
each mic and deliberately throws amplitude away (the PHAT weighting). This
module uses the opposite cue: HOW LOUD the sound is at each mic. The board
shadows mics facing away from the source, so the mics on the source's side
read a little louder (on the saved recordings: ~1-3 dB front vs rear). The
two cues fail differently, which is why fusing them is worth trying:

  * SRP-PHAT is precise but this array is tiny (2 cm), so its scan can have
    two near-equal peaks (typically a front/back mirror) and pick the
    wrong one.
  * The power vector is coarse (4 mics -> a smooth cosine lobe) but it is
    rarely 180 deg wrong once the mics are gain-calibrated, so it is a good
    tie-breaker.

Normalisation, in order (all of it is required, see the notes):
  1. DC removal per mic             - MEMS mics carry a DC offset that adds
                                      fake "power".
  2. Band-pass BAND_LOW_HZ..0.45*fs - drops rumble/hum (diffuse, equal at
                                      every mic, dilutes the cue) and the
                                      region near Nyquist.
  3. Per-mic gain calibration       - mic sensitivity tolerance (+-1..3 dB)
                                      is as big as the direction cue. On
                                      this board RL reads ~5 dB low in
                                      EVERY capture regardless of direction,
                                      which would drag every uncalibrated
                                      estimate toward FR. Measured with
                                      tools/calibrate_mic_gains.py and stored
                                      in recordings/mic_gain_cal.json.
  4. Remove the common level        - levels are taken relative to the mean
                                      of the 4 mics, so how loud the source
                                      is does not matter, only the
                                      differences between mics.

Same conventions as the rest of the app: compass bearing, 0=front,
90=right, clockwise, [0, 360).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from app.gcc_phat import EXCLUDED_CHANNELS, MIC_POSITIONS_M, wrap_360
from app.srp_phat import SrpPhatResult

GAIN_CAL_FILENAME = "mic_gain_cal.json"

BAND_LOW_HZ = 300.0
BAND_HIGH_FRACTION = 0.45  # of the sample rate (0.9 x Nyquist)
CLIP_LEVEL = 32767
# A clipped mic under-reports its level, which bends the vector away from
# the loudest (= nearest) mic. Even a little clipping matters here, unlike
# for TDOA.
CLIP_FRACTION_MAX = 0.001

# Fusion: fused(theta) = srp_norm(theta) + w * power_norm(theta), where
# w = POWER_FUSION_WEIGHT * min(1, strength / POWER_FULL_STRENGTH_DB).
# Both curves are scaled to [0, 1]. With w <= 0.5 the power cue cannot
# override a clearly dominant SRP peak, but it does decide between two
# near-equal SRP peaks. A weak power vector (no real level difference)
# gets proportionally less say. Tune both with tools/eval_recordings.py
# once you have captures with a known true angle.
POWER_FUSION_WEIGHT = 0.5
POWER_FULL_STRENGTH_DB = 2.0

# Bearing of each mic as seen from the array centre (FL ~313, FR ~47,
# RR ~133, RL ~227 for this 2.15 x 2.0 cm rectangle).
MIC_BEARINGS_DEG: dict[int, float] = {
    ch: wrap_360(float(np.degrees(np.arctan2(x, y)))) for ch, (x, y) in MIC_POSITIONS_M.items()
}


@dataclass
class PowerDoaResult:
    raw_level_db: dict[int, float]  # band-passed level relative to the 4-mic mean, BEFORE gain calibration
    level_db: dict[int, float]  # same, AFTER gain calibration - what the vector uses
    vector: tuple[float, float]  # (right, front) components, dB-weighted
    azimuth_deg: float
    strength_db: float  # |vector|: ~0 = no level difference = no direction info
    clipped_channels: list[int] = field(default_factory=list)
    calibrated: bool = False

    @property
    def usable(self) -> bool:
        return not self.clipped_channels

    def curve(self, angles_deg: np.ndarray) -> np.ndarray:
        """The power 'scan': projection of the vector onto each candidate
        direction - a cosine lobe peaking at azimuth_deg."""
        rad = np.radians(angles_deg)
        return self.vector[0] * np.sin(rad) + self.vector[1] * np.cos(rad)


@dataclass
class FusionResult:
    azimuth_deg: float
    angles_deg: np.ndarray
    srp_norm: np.ndarray
    power_norm: np.ndarray
    fused: np.ndarray
    power_weight: float  # 0 = power ignored (clipped / no info), POWER_FUSION_WEIGHT = full say


# -- calibration -------------------------------------------------------------


def load_gain_calibration(path: Path) -> dict[int, float] | None:
    """{channel: gain_db} from mic_gain_cal.json, or None if absent/broken."""
    try:
        data = json.loads(Path(path).read_text())
        return {int(ch): float(db) for ch, db in data["gain_db"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_gain_calibration(path: Path, gain_db: dict[int, float], note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "gain_db": {str(ch): round(db, 3) for ch, db in sorted(gain_db.items())},
                "note": note,
                "created": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )


# -- analysis ----------------------------------------------------------------


def preprocess(arrays: dict[int, np.ndarray], sample_rate: float) -> dict[int, np.ndarray]:
    """Steps 1+2 of the normalisation: DC removal and band-pass."""
    from scipy.signal import butter, sosfiltfilt

    high = BAND_HIGH_FRACTION * sample_rate
    low = min(BAND_LOW_HZ, high / 2.0)
    sos = butter(4, [low, high], btype="band", fs=sample_rate, output="sos")
    return {ch: sosfiltfilt(sos, a - np.mean(a)) for ch, a in arrays.items()}


def relative_levels_db(filtered: dict[int, np.ndarray]) -> dict[int, float]:
    """Mean-square level of each mic in dB, relative to the 4-mic mean (step 4)."""
    levels = {ch: 10.0 * np.log10(float(np.mean(a**2)) + 1e-12) for ch, a in filtered.items()}
    # Reference level = mean of the mics that are USED (EXCLUDED_CHANNELS are still reported).
    mean = float(np.mean([db for ch, db in levels.items() if ch not in EXCLUDED_CHANNELS]))
    return {ch: db - mean for ch, db in levels.items()}


def analyze(
    raw: dict[int, np.ndarray], filtered: dict[int, np.ndarray], gain_cal_db: dict[int, float] | None = None
) -> PowerDoaResult:
    """raw is used only for the clipping check; filtered is preprocess() output."""
    raw_rel = relative_levels_db(filtered)
    if gain_cal_db:
        corrected = {ch: db - gain_cal_db.get(ch, 0.0) for ch, db in raw_rel.items()}
        mean = float(np.mean([db for ch, db in corrected.items() if ch not in EXCLUDED_CHANNELS]))
        level = {ch: db - mean for ch, db in corrected.items()}
    else:
        level = dict(raw_rel)

    right = front = 0.0
    for ch, db in level.items():
        if ch in EXCLUDED_CHANNELS:
            continue
        bearing = np.radians(MIC_BEARINGS_DEG[ch])
        right += db * np.sin(bearing)
        front += db * np.cos(bearing)

    clipped = [
        ch for ch, a in raw.items() if ch not in EXCLUDED_CHANNELS and np.mean(np.abs(a) >= CLIP_LEVEL) > CLIP_FRACTION_MAX
    ]
    return PowerDoaResult(
        raw_level_db=raw_rel,
        level_db=level,
        vector=(right, front),
        azimuth_deg=wrap_360(float(np.degrees(np.arctan2(right, front)))),
        strength_db=float(np.hypot(right, front)),
        clipped_channels=clipped,
        calibrated=bool(gain_cal_db),
    )


def analyze_segments(
    arrays: dict[int, np.ndarray],
    sample_rate: float,
    segment_seconds: float,
    gain_cal_db: dict[int, float] | None = None,
) -> list[PowerDoaResult]:
    """One estimate per segment, same boundaries as the SRP/GCC segments so
    they fuse segment-for-segment. The filter runs over the whole capture
    first so segment edges get no filter start-up transient."""
    filtered = preprocess(arrays, sample_rate)
    segment_samples = int(segment_seconds * sample_rate)
    total = min(len(a) for a in arrays.values())
    out = []
    for i in range(total // segment_samples):
        sl = slice(i * segment_samples, (i + 1) * segment_samples)
        out.append(analyze({c: a[sl] for c, a in arrays.items()}, {c: a[sl] for c, a in filtered.items()}, gain_cal_db))
    return out


def _unit_range(x: np.ndarray) -> np.ndarray:
    span = float(np.max(x) - np.min(x))
    return (x - np.min(x)) / span if span > 0 else np.zeros_like(x)


def fuse(srp: SrpPhatResult, power: PowerDoaResult) -> FusionResult:
    angles = srp.angles_deg
    srp_norm = _unit_range(srp.power)
    power_norm = _unit_range(power.curve(angles))
    weight = 0.0
    # With a mic excluded and no gain calibration, the remaining mics' sensitivity
    # differences (several dB) are larger than the direction cue, so the power
    # vector would only bias the result: ignore it until mic_gain_cal.json exists.
    if power.usable and (power.calibrated or not EXCLUDED_CHANNELS):
        weight = POWER_FUSION_WEIGHT * min(1.0, power.strength_db / POWER_FULL_STRENGTH_DB)
    fused = srp_norm + weight * power_norm
    return FusionResult(
        azimuth_deg=wrap_360(float(angles[int(np.argmax(fused))])),
        angles_deg=angles,
        srp_norm=srp_norm,
        power_norm=power_norm,
        fused=fused,
        power_weight=weight,
    )
