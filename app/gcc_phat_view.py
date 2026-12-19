from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QDialog, QLabel, QVBoxLayout

from app.gcc_phat import (
    EXCLUDED_CHANNELS,
    GccPhatResult,
    MIC_LABELS_BY_CHANNEL,
    PairResult,
    analyze_all_pairs,
    circular_mean_deg,
)
from app.power_doa import MIC_BEARINGS_DEG, FusionResult, PowerDoaResult
from app.srp_phat import SrpPhatResult

if TYPE_CHECKING:
    from app.tdoa_session import TdoaSummary

_WAVEFORM_MAX_BINS = 4000  # min/max envelope bins per mic: keeps a 4 s capture fast to draw


def build_figure(
    waveforms: dict[int, np.ndarray],
    results: list[GccPhatResult],
    srp_results: list[SrpPhatResult],
    sample_rate: float,
    summary: TdoaSummary | None = None,
) -> Figure:
    """Builds the analysis figure comparing two independent azimuth
    estimation methods on the same capture, side by side: GCC-PHAT (see
    app/gcc_phat.py - per-pair TDOA peaks fit by least squares) and
    SRP-PHAT (see app/srp_phat.py - a single steered scan over candidate
    angles, summing every pair's correlation without picking per-pair
    peaks first). Layout: waveform preview + both polar plots on top, the
    representative segment-1 curves that back each method along the
    bottom (GCC-PHAT's 3 pairwise correlations, SRP-PHAT's power-vs-angle
    scan) - other segments' curves aren't shown here, just their
    summaries below."""
    has_power = summary is not None and bool(summary.power_segments)
    # Rows: waveform + polar plots / six pair correlations (2 rows x 3, SRP scan
    # tall on the right) / optional power + fusion row.
    figure = Figure(figsize=(14, 12.8 if has_power else 9.5))
    grid = figure.add_gridspec(
        4 if has_power else 3, 4, height_ratios=[1, 1.05, 1.05, 1.2] if has_power else [1, 1.05, 1.05]
    )

    # Samples per analysis segment (also used for the pair plots below).
    n_common = min(len(w) for w in waveforms.values())
    seg_samples = int(summary.segment_seconds * sample_rate) if summary is not None else n_common // len(results)
    seg_samples = max(1, min(seg_samples, n_common))

    _plot_waveforms(figure.add_subplot(grid[0, :2]), waveforms, sample_rate, seg_samples)
    _plot_gcc_azimuths(figure.add_subplot(grid[0, 2], projection="polar"), results)
    _plot_srp_azimuths(figure.add_subplot(grid[0, 3], projection="polar"), srp_results)

    # All six pairs for segment 1 (the per-pair curves in `results` only cover the
    # three pairs against the reference mic, which is an arbitrary choice).
    seg1 = {ch: w[:seg_samples] for ch, w in waveforms.items()}
    for i, (ref_channel, pair) in enumerate(analyze_all_pairs(seg1, sample_rate)):
        _plot_correlation(figure.add_subplot(grid[1 + i // 3, i % 3]), pair, ref_channel, segment_index=1)
    _plot_srp_power(figure.add_subplot(grid[1:3, 3]), srp_results[0], segment_index=1)

    if has_power:
        _plot_power_polar(figure.add_subplot(grid[3, 0], projection="polar"), summary)
        _plot_mic_levels(figure.add_subplot(grid[3, 1]), summary.power_segments, summary.gain_calibrated)
        _plot_fusion(figure.add_subplot(grid[3, 2:]), summary.fusion_segments, summary)

    gcc_reliable = [r.azimuth_deg for r in results if r.reliable_pair_count >= 2]
    gcc_summary = (
        f"GCC-PHAT {circular_mean_deg(gcc_reliable):.1f}° ({len(gcc_reliable)}/{len(results)} reliable)"
        if gcc_reliable
        else "GCC-PHAT UNRELIABLE"
    )
    srp_mean = circular_mean_deg([r.azimuth_deg for r in srp_results])
    title = f"{gcc_summary}   |   SRP-PHAT {srp_mean:.1f}°"
    if has_power:
        power_text = "clipped" if summary.power_azimuth_deg is None else f"{summary.power_azimuth_deg:.1f}°"
        cal_text = "" if summary.gain_calibrated else " (UNCALIBRATED)"
        title += f"   |   Power{cal_text} {power_text}   |   Fused {summary.fused_azimuth_deg:.1f}°"
    figure.suptitle(title + "   (0=front, 90=right)")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def _plot_waveforms(ax, waveforms: dict[int, np.ndarray], sample_rate: float, segment_samples: int | None = None) -> None:
    """Full capture, all mics, DC removed and stacked in lanes (same amplitude
    scale for every mic, so a quiet mic looks quiet). Dotted lines mark the
    analysis segment boundaries."""
    channels = sorted(waveforms)
    data = {ch: np.asarray(waveforms[ch], dtype=float) for ch in channels}
    data = {ch: a - np.mean(a) for ch, a in data.items()}
    peak = max(float(np.percentile(np.abs(a), 99.5)) for a in data.values()) or 1.0
    lane = 2.4 * peak
    n = min(len(a) for a in data.values())
    total_s = n / sample_rate
    bins = min(_WAVEFORM_MAX_BINS, n)
    edges = np.linspace(0, n, bins + 1).astype(int)
    for lane_index, ch in enumerate(channels):
        offset = -lane_index * lane
        a = data[ch][:n]
        if n > 2 * bins:  # min/max envelope per bin: draws every peak without 700k points
            lo = np.array([a[s:e].min() for s, e in zip(edges[:-1], edges[1:])])
            hi = np.array([a[s:e].max() for s, e in zip(edges[:-1], edges[1:])])
            t = np.repeat((edges[:-1] + edges[1:]) / 2.0 / sample_rate, 2)
            y = np.column_stack((lo, hi)).ravel()
        else:
            t, y = np.arange(n) / sample_rate, a
        ax.plot(t, y + offset, linewidth=0.6, color=f"C{lane_index}")
        ax.axhline(offset, color="#bbbbbb", linewidth=0.4, zorder=0)
    if segment_samples and segment_samples < n:
        for k in range(1, n // segment_samples + 1):
            if k * segment_samples < n:
                ax.axvline(k * segment_samples / sample_rate, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_yticks(
        [-i * lane for i in range(len(channels))],
        [MIC_LABELS_BY_CHANNEL.get(ch, str(ch)) + (" (excl.)" if ch in EXCLUDED_CHANNELS else "") for ch in channels],
    )
    ax.set_xlim(0, total_s)
    ax.set_ylim(-(len(channels) - 1) * lane - lane / 2, lane / 2)
    ax.set_title(f"Full waveform, all mics ({total_s:.1f} s, dotted = segment boundaries)")
    ax.set_xlabel("Time (s)")
    ax.tick_params(labelsize=8)


def _plot_gcc_azimuths(ax, results: list[GccPhatResult]) -> None:
    ax.set_theta_zero_location("N")  # 0 deg (front) points up
    ax.set_theta_direction(-1)  # 90 deg (right) goes clockwise

    reliable_azimuths = []
    for i, result in enumerate(results):
        is_reliable = result.reliable_pair_count >= 2
        color = "#3fae54" if is_reliable else "#c0392b"
        if is_reliable:
            reliable_azimuths.append(result.azimuth_deg)
        ax.plot([0, np.radians(result.azimuth_deg)], [0, 0.85], linewidth=1.5, color=color, alpha=0.7)
        ax.annotate(str(i + 1), (np.radians(result.azimuth_deg), 0.85), fontsize=7, color=color)

    if reliable_azimuths:
        mean_deg = circular_mean_deg(reliable_azimuths)
        ax.plot([0, np.radians(mean_deg)], [0, 1], linewidth=3, color="#1f77b4")
        ax.scatter([np.radians(mean_deg)], [1], s=60, color="#1f77b4", zorder=5)
        ax.set_title(f"GCC-PHAT: {mean_deg:.1f}°  ({len(reliable_azimuths)}/{len(results)} reliable)", fontsize=10)
    else:
        ax.set_title("GCC-PHAT: no reliable segments", fontsize=10)

    ax.set_ylim(0, 1)
    ax.set_yticklabels([])


def _plot_srp_azimuths(ax, results: list[SrpPhatResult]) -> None:
    """Mirrors _plot_gcc_azimuths(), but SRP-PHAT's dominance (peak/mean
    power - see SrpPhatResult.dominance) isn't a reliably calibrated
    reliability gate the way GCC-PHAT's per-pair confidence is: synthetic
    testing showed incoherent-noise dominance can occasionally exceed a
    genuine coherent signal's, so every segment is plotted the same way
    here rather than colored reliable/unreliable - the dominance value is
    shown per-segment in the text summary below for the user's own
    judgement instead."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    azimuths = [r.azimuth_deg for r in results]
    for i, result in enumerate(results):
        ax.plot([0, np.radians(result.azimuth_deg)], [0, 0.85], linewidth=1.5, color="#8a5fc0", alpha=0.7)
        ax.annotate(str(i + 1), (np.radians(result.azimuth_deg), 0.85), fontsize=7, color="#8a5fc0")

    mean_deg = circular_mean_deg(azimuths)
    ax.plot([0, np.radians(mean_deg)], [0, 1], linewidth=3, color="#e07b00")
    ax.scatter([np.radians(mean_deg)], [1], s=60, color="#e07b00", zorder=5)
    ax.set_title(f"SRP-PHAT: {mean_deg:.1f}°  (mean of {len(results)} segments)", fontsize=10)

    ax.set_ylim(0, 1)
    ax.set_yticklabels([])


def _plot_correlation(ax, pair: PairResult, reference_channel: int, segment_index: int) -> None:
    lags_us = pair.lags_seconds * 1e6
    excluded_mics = [
        MIC_LABELS_BY_CHANNEL.get(c, str(c)) for c in (pair.channel, reference_channel) if c in EXCLUDED_CHANNELS
    ]
    line_color = "#1f77b4" if pair.reliable else ("#777777" if excluded_mics else "#c0392b")
    ax.plot(lags_us, pair.correlation, linewidth=1, color=line_color)
    tau_us = pair.tau_seconds * 1e6
    ax.axvline(tau_us, color="#c0392b", linestyle="--", linewidth=1)
    if excluded_mics:
        ax.set_facecolor("#ececec")  # grey backdrop: not used in any direction estimate
    elif not pair.reliable:
        ax.set_facecolor("#fdecea")  # light red backdrop: no real peak found, don't trust this delay
    channel_label = MIC_LABELS_BY_CHANNEL.get(pair.channel, str(pair.channel))
    ref_label = MIC_LABELS_BY_CHANNEL.get(reference_channel, str(reference_channel))
    if excluded_mics:
        confidence_note = f" — EXCLUDED ({', '.join(excluded_mics)})"
    else:
        confidence_note = "" if pair.reliable else " — LOW CONFIDENCE"
    ax.set_title(
        f"GCC-PHAT {channel_label} vs {ref_label} (seg {segment_index})\n{tau_us:.1f}µs{confidence_note}", fontsize=9
    )
    ax.set_xlabel("Lag (µs)", fontsize=8)
    ax.tick_params(labelsize=7)


def _plot_srp_power(ax, result: SrpPhatResult, segment_index: int) -> None:
    ax.plot(result.angles_deg, result.power, linewidth=1, color="#8a5fc0")
    ax.axvline(result.azimuth_deg, color="#e07b00", linestyle="--", linewidth=1)
    excluded = ", ".join(MIC_LABELS_BY_CHANNEL.get(c, str(c)) for c in sorted(EXCLUDED_CHANNELS))
    ax.set_title(
        f"SRP-PHAT scan (seg {segment_index}): peak {result.azimuth_deg:.1f}° "
        f"(dominance {result.dominance:.1f})" + (f"\n{excluded} excluded" if excluded else ""),
        fontsize=9,
    )
    ax.set_xlabel("Candidate azimuth (°)", fontsize=8)
    ax.set_ylabel("Steered power", fontsize=8)
    ax.tick_params(labelsize=7)


_POWER_COLOR = "#2a9d55"
_SRP_COLOR = "#e07b00"
_FUSED_COLOR = "#111111"


def _plot_power_polar(ax, summary: TdoaSummary) -> None:
    """Per-mic calibrated level (dB vs the 4-mic mean, averaged over
    segments) drawn as a spoke at each mic's bearing (dotted ring = 0 dB),
    plus the three direction estimates as arrows: SRP-PHAT, power vector
    and fused."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    segs = summary.power_segments
    levels = {ch: float(np.mean([p.level_db[ch] for p in segs])) for ch in segs[0].level_db}
    span = max(3.0, max(abs(v) for v in levels.values()) * 1.2)  # radius 0 = -span dB, 1 = +span dB
    for ch, db in sorted(levels.items()):
        r = 0.5 + 0.5 * db / span
        theta = np.radians(MIC_BEARINGS_DEG[ch])
        ax.plot([theta, theta], [0, r], color=_POWER_COLOR, linewidth=5, alpha=0.35, solid_capstyle="butt")
        excl = " (excl.)" if ch in EXCLUDED_CHANNELS else ""
        ax.annotate(f"{MIC_LABELS_BY_CHANNEL.get(ch, ch)}{excl}\n{db:+.1f}dB", (theta, min(r + 0.1, 0.98)),
                    fontsize=7, ha="center", color=_POWER_COLOR)
    ring = np.linspace(0, 2 * np.pi, 120)
    ax.plot(ring, np.full_like(ring, 0.5), color="#999999", linewidth=0.6, linestyle=":")

    arrows = [(summary.srp_azimuth_deg, _SRP_COLOR, 2.0, 0.9)]
    if summary.power_azimuth_deg is not None:
        arrows.append((summary.power_azimuth_deg, _POWER_COLOR, 2.5, 0.75))
    if summary.fused_azimuth_deg is not None:
        arrows.append((summary.fused_azimuth_deg, _FUSED_COLOR, 2.0, 1.0))
    for az, color, width, length in arrows:
        ax.annotate("", xy=(np.radians(az), length), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width))
    power_text = (
        "clipped" if summary.power_azimuth_deg is None
        else f"{summary.power_azimuth_deg:.0f}° ({summary.power_strength_db:.1f} dB)"
    )
    ax.set_title(f"Power {power_text}\nSRP {summary.srp_azimuth_deg:.0f}°   fused {summary.fused_azimuth_deg:.0f}°", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])


def _plot_mic_levels(ax, segments: list[PowerDoaResult], calibrated: bool) -> None:
    """Raw vs gain-calibrated level per mic. A mic that sits far from 0 in
    EVERY capture, whatever the direction, is a gain mismatch, not sound."""
    channels = sorted(segments[0].level_db)
    raw = [float(np.mean([p.raw_level_db[ch] for p in segments])) for ch in channels]
    cal = [float(np.mean([p.level_db[ch] for p in segments])) for ch in channels]
    x = np.arange(len(channels))
    ax.bar(x - 0.2, raw, width=0.4, color="#bbbbbb", label="raw")
    ax.bar(x + 0.2, cal, width=0.4, color=_POWER_COLOR, label="calibrated" if calibrated else "used (no calibration)")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(
        x,
        [MIC_LABELS_BY_CHANNEL.get(ch, str(ch)) + ("\n(excluded)" if ch in EXCLUDED_CHANNELS else "") for ch in channels],
    )
    ax.set_ylabel("dB vs mean of used mics" if EXCLUDED_CHANNELS else "dB vs 4-mic mean", fontsize=8)
    clipped = sorted({ch for p in segments for ch in p.clipped_channels})
    note = "" if not clipped else "  CLIPPED: " + ",".join(MIC_LABELS_BY_CHANNEL.get(c, str(c)) for c in clipped)
    ax.set_title(("Mic levels" if calibrated else "Mic levels - UNCALIBRATED") + note, fontsize=9,
                 color="#c0392b" if (clipped or not calibrated) else "black")
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)


def _plot_fusion(ax, fusion: list[FusionResult], summary: TdoaSummary) -> None:
    """Scans averaged over segments, each scaled to [0, 1]: SRP-PHAT, the
    power lobe, and the fused curve that picks the final angle."""
    angles = fusion[0].angles_deg
    srp = np.mean([f.srp_norm for f in fusion], axis=0)
    pwr = np.mean([f.power_norm for f in fusion], axis=0)
    fused = np.mean([f.fused for f in fusion], axis=0)
    weight = float(np.mean([f.power_weight for f in fusion]))
    ax.plot(angles, srp, color=_SRP_COLOR, linewidth=1.2, label="SRP-PHAT (norm.)")
    ax.plot(angles, pwr, color=_POWER_COLOR, linewidth=1.2, label="Power lobe (norm.)")
    ax.plot(angles, fused, color=_FUSED_COLOR, linewidth=1.8, label=f"Fused = SRP + {weight:.2f} x power")
    if summary.fused_azimuth_deg is not None:
        ax.axvline(summary.fused_azimuth_deg, color=_FUSED_COLOR, linestyle="--", linewidth=1)
    ax.axvline(summary.srp_azimuth_deg, color=_SRP_COLOR, linestyle=":", linewidth=1)
    if summary.power_azimuth_deg is not None:
        ax.axvline(summary.power_azimuth_deg, color=_POWER_COLOR, linestyle=":", linewidth=1)
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("Candidate azimuth (°)", fontsize=8)
    ax.set_title(f"Fusion (mean of {len(fusion)} segments): fused {summary.fused_azimuth_deg:.1f}°", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)


def _format_segment_summary(
    results: list[GccPhatResult],
    srp_results: list[SrpPhatResult],
    segment_seconds: float,
    summary: TdoaSummary | None = None,
) -> str:
    lines = []
    power = summary.power_segments if summary is not None else []
    fusion = summary.fusion_segments if summary is not None else []
    for i, (result, srp_result) in enumerate(zip(results, srp_results)):
        start_s = i * segment_seconds
        is_reliable = result.reliable_pair_count >= 2
        flag = "" if is_reliable else "  (UNRELIABLE)"
        lines.append(
            f"Segment {i + 1} [{start_s:.0f}-{start_s + segment_seconds:.0f}s]: "
            f"GCC-PHAT {result.azimuth_deg:6.1f}° ({result.reliable_pair_count}/{len(result.pairs)} pairs){flag}"
            f"   |   SRP-PHAT {srp_result.azimuth_deg:6.1f}° (dominance {srp_result.dominance:4.1f})"
        )
        if i < len(power) and i < len(fusion):
            p = power[i]
            ptxt = f"{p.azimuth_deg:6.1f}° ({p.strength_db:3.1f} dB)" if p.usable else "  clipped"
            lines[-1] += f"   |   Power {ptxt}   |   Fused {fusion[i].azimuth_deg:6.1f}°"
    return "\n".join(lines)


class GccPhatDialog(QDialog):
    def __init__(
        self,
        waveforms: dict[int, np.ndarray],
        results: list[GccPhatResult],
        srp_results: list[SrpPhatResult],
        sample_rate: float,
        segment_seconds: float,
        parent=None,
        summary: TdoaSummary | None = None,
        save_path=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("GCC-PHAT / SRP-PHAT / Power Analysis")
        self.resize(1300, 980 if summary is not None else 820)

        figure = build_figure(waveforms, results, srp_results, sample_rate, summary)
        canvas = FigureCanvasQTAgg(figure)
        if save_path is not None:
            # Saved before the dialog resizes the canvas, so the file keeps the figure's own size.
            try:
                figure.savefig(save_path, dpi=120)
            except Exception as e:
                print(f"Could not save analysis plot to {save_path}: {e}")

        summary_label = QLabel(_format_segment_summary(results, srp_results, segment_seconds, summary))
        summary_label.setStyleSheet("font-family: monospace;")

        layout = QVBoxLayout(self)
        layout.addWidget(canvas, stretch=1)
        layout.addWidget(summary_label)
