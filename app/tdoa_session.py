"""Qt-free glue for one 4-mic capture: sanity-check it, run both TDOA
methods, save it, and score it against a known direction.

Kept separate from the UI so the exact same code path serves the live app,
the offline evaluator (tools/eval_recordings.py) and the synthetic
self-test (tools/tdoa_selftest.py) - one definition of "how we estimate an
angle", so the accuracy numbers you measure are the numbers the app shows.
"""

from __future__ import annotations

import csv
import itertools
import json
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from app.gcc_phat import EXCLUDED_CHANNELS, GccPhatResult, circular_mean_deg
from app.gcc_phat import analyze_segments as gcc_analyze_segments
from app import power_doa
from app.power_doa import FusionResult, PowerDoaResult
from app.protocol import MIC_LABELS
from app.srp_phat import SrpPhatResult
from app.srp_phat import analyze_segments as srp_analyze_segments

META_FILENAME = "meta.json"
ACCURACY_CSV = "accuracy.csv"

# A mic whose RMS (int16 units) is below this is considered dead/unplugged.
DEAD_RMS = 3.0
CLIP_FRACTION_WARN = 0.01


def wrap_deg(angle: float) -> float:
    """Wrap to (-180, 180]."""
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def angular_error_deg(estimate: float, truth: float) -> float:
    """Signed error estimate - truth, wrapped to (-180, 180]."""
    return wrap_deg(estimate - truth)


def choose_segment_seconds(total_seconds: float) -> float:
    """Aim for ~4 independent estimates per capture (1s segments for the
    usual 4s Wi-Fi or USB capture, 2s for a 10s capture). 0.2s is the floor: below
    that the PHAT peak gets too noisy to trust."""
    if total_seconds >= 10.0:
        return 2.0
    return max(0.2, round(total_seconds / 4.0, 2))


@dataclass
class CaptureCheck:
    """Health of the raw capture itself, before any direction maths."""

    rms: dict[int, float]
    clip_fraction: dict[int, float]
    lengths: dict[int, int]
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings


def check_capture(arrays: dict[int, np.ndarray]) -> CaptureCheck:
    rms = {ch: float(np.sqrt(np.mean(a**2))) if len(a) else 0.0 for ch, a in arrays.items()}
    clip = {ch: float(np.mean(np.abs(a) >= 32000)) if len(a) else 0.0 for ch, a in arrays.items()}
    lengths = {ch: int(len(a)) for ch, a in arrays.items()}
    check = CaptureCheck(rms=rms, clip_fraction=clip, lengths=lengths)

    for ch in range(4):
        label = MIC_LABELS[ch]
        if ch not in arrays or lengths.get(ch, 0) == 0:
            check.warnings.append(f"{label}: no data")
        elif rms[ch] < DEAD_RMS:
            check.warnings.append(f"{label}: silent (RMS {rms[ch]:.1f}) - dead mic, wiring, or no clock?")
        if clip.get(ch, 0.0) > CLIP_FRACTION_WARN:
            check.warnings.append(f"{label}: clipping ({clip[ch] * 100:.1f}% of samples) - lower SAMPLE_SHIFT gain")
    if len(set(lengths.values())) > 1:
        check.warnings.append(
            "channel lengths differ " + str({MIC_LABELS[c]: n for c, n in sorted(lengths.items())})
            + " - capture was NOT simultaneous (dropped samples)"
        )
    return check


# -- mic timing check ----------------------------------------------------------
# FL/FR are on I2S bus A and RR/RL on bus B. Within a bus both mics share a
# clock; across buses they only share one if the firmware syncs them. For a
# plane wave from ANY direction:
#   * FL->FR and RL->RR measure the same left-right delay, |.| <= width/c (63us)
#   * the 4 cross-bus pairs, after removing that left-right part, all give the
#     same front->rear delay, |.| <= depth/c (58us)
# A bus-to-bus offset adds to every cross pair alike - indistinguishable from
# a front/back delay, so it cannot be corrected from the audio. Violations
# of the above therefore mean TDOA (GCC and SRP) cannot be trusted for this
# capture; the power estimate does not depend on timing and still can be.
TIMING_TOL_US = 30.0  # allowed disagreement between delays that should match
_FL, _FR, _RR, _RL = 0, 1, 2, 3


def check_timing(arrays: dict[int, np.ndarray], sample_rate: int) -> list[str]:
    from app.gcc_phat import MIC_DEPTH_M, MIC_WIDTH_M, PHYSICAL_TAU_MARGIN, SPEED_OF_SOUND_M_S, gcc_phat

    if not all(ch in arrays for ch in range(4)):
        return []
    sig = {ch: a - np.mean(a) for ch, a in arrays.items()}

    def tau_us(a: int, b: int) -> float:  # how much later b hears it than a
        t, *_ = gcc_phat(sig[b], sig[a], sample_rate, max_tau=400e-6)
        return t * 1e6

    used = [ch for ch in range(4) if ch not in EXCLUDED_CHANNELS]
    if len(used) < 4:
        # With a mic excluded the four-pair bus-offset test is impossible (a bus
        # offset is indistinguishable from a front/back delay), so only check
        # that every remaining pair's delay is one sound could physically make.
        from app.gcc_phat import MIC_POSITIONS_M

        bad = []
        for a, b in itertools.combinations(used, 2):
            dist = float(np.linalg.norm(np.array(MIC_POSITIONS_M[b]) - np.array(MIC_POSITIONS_M[a])))
            limit = dist / SPEED_OF_SOUND_M_S * 1e6 * PHYSICAL_TAU_MARGIN
            t = tau_us(a, b)
            if abs(t) > limit:
                bad.append(f"{MIC_LABELS[a]}>{MIC_LABELS[b]} {t:+.0f}us (limit {limit:.0f}us)")
        if bad:
            excl = ",".join(MIC_LABELS[c] for c in sorted(EXCLUDED_CHANNELS))
            return [f"mic timing ({excl} excluded): {'; '.join(bad)} - delay not physically possible (noise or sampling)"]
        return []

    width_us = MIC_WIDTH_M / SPEED_OF_SOUND_M_S * 1e6 * PHYSICAL_TAU_MARGIN
    depth_us = MIC_DEPTH_M / SPEED_OF_SOUND_M_S * 1e6 * PHYSICAL_TAU_MARGIN
    lr_a, lr_b = tau_us(_FL, _FR), tau_us(_RL, _RR)
    lr = (lr_a + lr_b) / 2.0
    front_rear = [tau_us(_FL, _RL), tau_us(_FR, _RR), tau_us(_FL, _RR) - lr, tau_us(_FR, _RL) + lr]

    warnings = []
    bad_lr = [f"{name} {v:+.0f}us" for name, v in (("FL>FR", lr_a), ("RL>RR", lr_b)) if abs(v) > width_us]
    if bad_lr:
        warnings.append(f"mic timing: {', '.join(bad_lr)} beyond the physical {width_us:.0f}us - L/R slots out of step")
    elif abs(lr_a - lr_b) > TIMING_TOL_US:
        warnings.append(
            f"mic timing: left-right delay differs between buses (A {lr_a:+.0f}us, B {lr_b:+.0f}us) - "
            "a bus has its L/R slots shifted"
        )
    spread = float(np.max(front_rear) - np.min(front_rear))
    worst = float(max(front_rear, key=abs))
    values = ", ".join(f"{v:+.0f}" for v in front_rear)
    if spread > 2 * TIMING_TOL_US:
        # A bus offset shifts all four alike, so disagreement is bad estimates.
        warnings.append(
            f"mic timing: cross-bus delays disagree (front->rear {values}us) - "
            "TDOA unreliable, cannot judge bus sync"
        )
    elif abs(worst) > depth_us:
        warnings.append(
            f"mic timing: consistent cross-bus offset (front->rear {values}us, "
            f"physical max {depth_us:.0f}us) - check bus sync"
        )
    return warnings


@dataclass
class TdoaSummary:
    gcc_azimuth_deg: float | None  # None when no segment had >= 2 reliable pairs
    gcc_reliable_segments: int
    srp_azimuth_deg: float
    segments: int
    segment_seconds: float
    sample_rate: int
    check: CaptureCheck
    # Level-based estimate (app/power_doa.py) and its fusion with SRP-PHAT.
    # None when every segment was clipped (levels untrustworthy).
    power_azimuth_deg: float | None = None
    power_strength_db: float = 0.0
    fused_azimuth_deg: float | None = None
    gain_calibrated: bool = False
    power_segments: list[PowerDoaResult] = field(default_factory=list)
    fusion_segments: list[FusionResult] = field(default_factory=list)

    @property
    def best_azimuth_deg(self) -> float:
        """SRP-PHAT is the headline number: it uses every mic pair and
        degrades gracefully, where GCC-PHAT can end up with no usable
        segment at all."""
        return self.srp_azimuth_deg


def analyze_capture(
    arrays: dict[int, np.ndarray],
    sample_rate: int,
    segment_seconds: float | None = None,
    gain_cal_db: dict[int, float] | None = None,
) -> tuple[list[GccPhatResult], list[SrpPhatResult], TdoaSummary]:
    n = min(len(a) for a in arrays.values())
    total_seconds = n / float(sample_rate)
    if segment_seconds is None:
        segment_seconds = choose_segment_seconds(total_seconds)
    arrays = {ch: a[:n] for ch, a in arrays.items()}  # truncate to common length

    gcc_results = gcc_analyze_segments(arrays, sample_rate, segment_seconds=segment_seconds)
    srp_results = srp_analyze_segments(arrays, sample_rate, segment_seconds=segment_seconds)
    if not gcc_results or not srp_results:
        raise ValueError(f"capture too short ({total_seconds:.2f}s) for {segment_seconds}s segments")

    reliable = [r.azimuth_deg for r in gcc_results if r.reliable_pair_count >= 2]

    power_segments = power_doa.analyze_segments(arrays, sample_rate, segment_seconds, gain_cal_db)
    fusion_segments = [power_doa.fuse(s, p) for s, p in zip(srp_results, power_segments)]
    usable_power = [p for p in power_segments if p.usable]
    # Overall power vector = mean of the per-segment vectors (keeps strength meaningful).
    if usable_power:
        right = float(np.mean([p.vector[0] for p in usable_power]))
        front = float(np.mean([p.vector[1] for p in usable_power]))
        power_az = float(np.degrees(np.arctan2(right, front))) % 360.0
        power_strength = float(np.hypot(right, front))
    else:
        power_az, power_strength = None, 0.0

    check = check_capture(arrays)
    check.warnings.extend(check_timing(arrays, sample_rate))

    summary = TdoaSummary(
        gcc_azimuth_deg=circular_mean_deg(reliable) if reliable else None,
        gcc_reliable_segments=len(reliable),
        srp_azimuth_deg=circular_mean_deg([r.azimuth_deg for r in srp_results]),
        segments=len(gcc_results),
        segment_seconds=segment_seconds,
        sample_rate=int(sample_rate),
        check=check,
        power_azimuth_deg=power_az,
        power_strength_db=power_strength,
        fused_azimuth_deg=circular_mean_deg([f.azimuth_deg for f in fusion_segments]) if fusion_segments else None,
        gain_calibrated=bool(gain_cal_db),
        power_segments=power_segments,
        fusion_segments=fusion_segments,
    )
    return gcc_results, srp_results, summary


# -- persistence -------------------------------------------------------------


def save_capture(
    out_dir: Path,
    channels: dict[int, bytes],
    sample_rate: int,
    source: str,
    true_angle_deg: float | None = None,
    summary: TdoaSummary | None = None,
) -> None:
    """Writes mic<n>_<label>.wav for every channel plus meta.json (sample
    rate, how it was captured, the ground-truth angle if known, and what
    the live analysis said) so tools/eval_recordings.py can re-score it
    later with improved algorithms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for channel, pcm in sorted(channels.items()):
        label = MIC_LABELS[channel] if channel < len(MIC_LABELS) else str(channel)
        with wave.open(str(out_dir / f"mic{channel}_{label}.wav"), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm)

    meta: dict = {
        "sample_rate": int(sample_rate),
        "source": source,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "true_angle_deg": true_angle_deg,
    }
    if summary is not None:
        meta["live_result"] = {
            "gcc_azimuth_deg": summary.gcc_azimuth_deg,
            "gcc_reliable_segments": summary.gcc_reliable_segments,
            "srp_azimuth_deg": summary.srp_azimuth_deg,
            "segments": summary.segments,
            "power_azimuth_deg": summary.power_azimuth_deg,
            "power_strength_db": summary.power_strength_db,
            "fused_azimuth_deg": summary.fused_azimuth_deg,
            "gain_calibrated": summary.gain_calibrated,
            "warnings": summary.check.warnings,
        }
    (out_dir / META_FILENAME).write_text(json.dumps(meta, indent=2))


def load_capture(directory: Path) -> tuple[dict[int, np.ndarray], int, dict]:
    """Inverse of save_capture(). Returns (float arrays by channel, sample
    rate, meta dict). meta is {} for old recordings without meta.json."""
    meta_path = directory / META_FILENAME
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    arrays: dict[int, np.ndarray] = {}
    sample_rate = int(meta.get("sample_rate", 0))
    for wav_path in sorted(directory.glob("mic*_*.wav")):
        channel = int(wav_path.name[3 : wav_path.name.index("_")])
        with wave.open(str(wav_path), "rb") as wav_file:
            sample_rate = sample_rate or wav_file.getframerate()
            arrays[channel] = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16).astype(
                np.float64
            )
    return arrays, sample_rate, meta


def append_accuracy_row(
    recordings_dir: Path, capture_name: str, summary: TdoaSummary, true_angle_deg: float
) -> tuple[float, float | None]:
    """Appends one row to recordings/accuracy.csv and returns
    (srp_error_deg, gcc_error_deg_or_None), both signed estimate - truth."""
    srp_err = angular_error_deg(summary.srp_azimuth_deg, true_angle_deg)
    gcc_err = (
        angular_error_deg(summary.gcc_azimuth_deg, true_angle_deg) if summary.gcc_azimuth_deg is not None else None
    )
    path = recordings_dir / ACCURACY_CSV
    new_file = not path.exists()
    recordings_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(
                ["capture", "true_deg", "srp_deg", "srp_err_deg", "gcc_deg", "gcc_err_deg", "gcc_reliable", "segments",
                 "power_deg", "power_err_deg", "fused_deg", "fused_err_deg", "gain_calibrated"]
            )
        writer.writerow(
            [
                capture_name,
                f"{true_angle_deg:.1f}",
                f"{summary.srp_azimuth_deg:.1f}",
                f"{srp_err:.1f}",
                "" if summary.gcc_azimuth_deg is None else f"{summary.gcc_azimuth_deg:.1f}",
                "" if gcc_err is None else f"{gcc_err:.1f}",
                summary.gcc_reliable_segments,
                summary.segments,
                *_angle_and_error(summary.power_azimuth_deg, true_angle_deg),
                *_angle_and_error(summary.fused_azimuth_deg, true_angle_deg),
                int(summary.gain_calibrated),
            ]
        )
    return srp_err, gcc_err


def _angle_and_error(angle: float | None, truth: float) -> tuple[str, str]:
    if angle is None:
        return "", ""
    return f"{angle:.1f}", f"{angular_error_deg(angle, truth):.1f}"


# -- sample-rate sweep -------------------------------------------------------

SWEEP_DIVISORS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
SWEEP_MIN_RATE_HZ = 1500


def sweep_rates(arrays: dict[int, np.ndarray], native_rate: int) -> list[tuple[int, float]]:
    """Re-analyse ONE recording at native_rate/k for several k (anti-aliased
    integer downsampling) and return [(rate_hz, srp_azimuth_deg), ...].
    Same acoustic scene at every rate, so differences are purely the effect
    of the sample rate - this is how to find the lowest rate that still
    gives a decent angle."""
    from scipy.signal import resample_poly

    out: list[tuple[int, float]] = []
    for k in SWEEP_DIVISORS:
        rate = native_rate // k
        if rate < SWEEP_MIN_RATE_HZ:
            break
        ch = arrays if k == 1 else {c: resample_poly(a, 1, k) for c, a in arrays.items()}
        try:
            _, srp, summary = analyze_capture(ch, rate)
        except ValueError:
            continue
        out.append((rate, summary.srp_azimuth_deg))
    return out


def append_sweep_rows(
    recordings_dir: Path, capture_name: str, true_angle_deg: float, sweep: list[tuple[int, float]]
) -> None:
    path = recordings_dir / "rate_sweep.csv"
    new_file = not path.exists()
    recordings_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["capture", "true_deg", "rate_hz", "srp_deg", "srp_err_deg"])
        for rate, az in sweep:
            writer.writerow([capture_name, f"{true_angle_deg:.1f}", rate, f"{az:.1f}", f"{angular_error_deg(az, true_angle_deg):.1f}"])
