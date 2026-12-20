"""Comparative FFT, harmonic order, spectral band, narrowband whine, and downshift
analysis of Ferrari F1 pole-lap onboard audio across 2022-2026.

Maps measured acoustic deltas directly onto F1V6Synth (v4) DSP parameters
anchored to 2022 (videoplayback.m4a) as the baseline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import av
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = REPO_ROOT / "artifacts" / "ferrari_2023_2026_fft_profiles.json"

AUDIO_SOURCES: dict[str, Path] = {
    "2022": REPO_ROOT / "videoplayback.m4a",
    "2023": Path(
        r"C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\.user_uploaded\uploaded_media_0_1797484640400.mp3"
    ),
    "2024": Path(
        r"C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\.user_uploaded\uploaded_media_1_1797484640400.mp3"
    ),
    "2025": Path(
        r"C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\.user_uploaded\uploaded_media_2_1797484640400.mp3"
    ),
    "2026": Path(
        r"C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\.user_uploaded\uploaded_media_3_1797484640400.mp3"
    ),
}

# F1V6Synth (v4) 2022 baseline parameters from scripts/generate_telemetry_overlay.py
F1V6_V4_BASELINE: dict[str, Any] = {
    "mix": {"master": 0.65, "exhaust": 0.92, "grit": 0.78, "wind": 0.30},
    "orders_base_gain": {
        "o05": 0.18,
        "o10": 0.16,
        "o15": 0.62,
        "o20": 0.95,
        "o25": 0.26,
        "o30": 0.58,
        "o45": 0.34,
        "o90": 0.16,
    },
    "orders_full_throttle_gain": {
        "o15": 0.62,
        "o20": 0.95,
        "o30": 0.68,
        "o45": 0.40,
        "o90": 0.20,
    },
    "formant_eq": {
        "eqBass": {"type": "lowshelf", "frequency": 135.0, "gain": 5.5},
        "eqGrunt": {"type": "peaking", "frequency": 265.0, "Q": 1.1, "gain": 5.0},
        "eqChest": {"type": "peaking", "frequency": 410.0, "Q": 1.4, "gain": 3.5},
        "eqScoop": {"type": "peaking", "frequency": 1000.0, "Q": 0.9, "gain": -9.5},
        "eqPresence": {"type": "peaking", "frequency": 2700.0, "Q": 1.2, "gain": 4.0},
        "exhaustLP_max_hz": 4100.0,
    },
    "shaper": {"drive": 3.1, "asymmetry": 0.13},
    "imperfections": {
        "jitter_scale": 1.0,
        "flutter_scale": 1.0,
        "crackle_gain_scale": 1.0,
        "pipe_delay_ms": 2.4,
        "pipe_wet_base": 0.28,
        "pipe_fb_base": 0.14,
    },
    "turbo_mguk": {
        "turbo_freq_base_hz": 2100.0,
        "turbo_freq_span_hz": 1900.0,
        "mguk_freq_base_hz": 1150.0,
        "mguk_freq_span_hz": 1650.0,
        "mguk_brk_offset_hz": 320.0,
        "turbo_filter_Q": 4.2,
        "elec_level_scale": 1.0,
    },
    "downshift_envelope": {
        "blip_spacing_ms": 170.0,
        "blip_dur_ms": 115.0,
        "blip_pitch_bump": 0.055,
        "upshift_pop_ms": 16.0,
    },
}

SPECTRAL_BANDS: list[tuple[str, float, float]] = [
    ("sub_bass_60_180_hz", 60.0, 180.0),
    ("v6_core_180_600_hz", 180.0, 600.0),
    ("mid_exhaust_bark_600_1600_hz", 600.0, 1600.0),
    ("upper_exhaust_formant_1600_3500_hz", 1600.0, 3500.0),
    ("mguk_gear_whine_3500_7500_hz", 3500.0, 7500.0),
    ("turbo_ultra_high_whine_7500_14000_hz", 7500.0, 14000.0),
]

THIRD_OCTAVE_CENTERS = [
    63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
    800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500,
]

# Firing-order multiples of f0 = RPM / 20 (= 3 * fc)
FIRING_ORDERS: list[tuple[str, float]] = [
    ("0.5x", 0.5),
    ("1.0x", 1.0),
    ("1.5x", 1.5),
    ("2.0x", 2.0),
    ("3.0x", 3.0),
    ("4.0x", 4.0),
    ("5.0x", 5.0),
    ("6.0x", 6.0),
]

# Crankshaft-order multiples of fc = RPM / 60 (direct F1V6Synth oscillators)
CRANK_ORDERS: list[tuple[str, float]] = [
    ("0.5x_o05", 0.5),
    ("1.0x_o10", 1.0),
    ("1.5x_o15", 1.5),
    ("2.0x_o20", 2.0),
    ("2.5x_o25", 2.5),
    ("3.0x_o30", 3.0),
    ("4.5x_o45", 4.5),
    ("6.0x", 6.0),
    ("9.0x_o90", 9.0),
]


def decode_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    """Decode audio file (.m4a / .mp3 / .webm) to peak-normalized mono float32 PCM via PyAV."""
    container = av.open(str(path))
    stream = container.streams.audio[0]
    sr = int(stream.rate)
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=1)
        chunks.append(arr.astype(np.float32))
    container.close()
    pcm = np.concatenate(chunks)
    peak = float(np.max(np.abs(pcm))) if len(pcm) > 0 else 1.0
    if peak > 0:
        pcm = pcm / peak
    return pcm, sr


def detect_clean_lap_window(pcm: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Trim intro commentary/silence and outro music/radio/trailing silence.

    Returns (t_start_sec, t_end_sec, active_end_sec).
    """
    dur_s = len(pcm) / sr
    hop = sr // 2
    rms_db = np.array([
        20.0 * math.log10(max(1e-7, float(np.sqrt(np.mean(pcm[i : i + hop] ** 2)))))
        for i in range(0, len(pcm) - hop, hop)
    ])
    peak_rms = float(np.max(rms_db))
    active_bins = np.where(rms_db > peak_rms - 25.0)[0]
    active_end_s = float((active_bins[-1] + 1) * 0.5) if len(active_bins) > 0 else dur_s

    # Detect abrupt outro music/radio shift after t=72s (centroid drop < 950 Hz or RMS jump > +3 dB)
    outro_cut = min(active_end_s - 14.0, dur_s - 16.0)
    win_2s = 2 * sr
    for t_s in range(72, int(min(active_end_s, dur_s)) - 2, 2):
        seg = pcm[t_s * sr : t_s * sr + win_2s]
        f, pxx = signal.welch(seg, fs=sr, nperseg=min(4096, len(seg)))
        cent = float(np.sum(f * pxx) / max(1e-12, float(np.sum(pxx))))
        seg_rms = 20.0 * math.log10(max(1e-7, float(np.sqrt(np.mean(seg ** 2)))))
        if cent < 980.0 and t_s >= 80:
            outro_cut = min(outro_cut, float(t_s))
            break
        if seg_rms > float(np.median(rms_db[24:140])) + 4.5 and t_s >= 80:
            outro_cut = min(outro_cut, float(t_s))
            break

    t_start = 12.0
    t_end = max(t_start + 30.0, min(outro_cut, active_end_s - 12.0))
    return round(t_start, 2), round(t_end, 2), round(active_end_s, 2)


def track_crank_frequency(
    freqs: np.ndarray,
    pwr_db: np.ndarray,
    fc_min: float = 110.0,
    fc_max: float = 225.0,
    step_hz: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized blind harmonic tracker for V6 crankshaft frequency fc = RPM / 60.

    Uses Ferrari V6 harmonic comb (1.5x, 2.0x, 3.0x, 4.5x, 6.0x) minus non-harmonic
    inter-order valleys (1.25x, 2.5x, 3.5x) to prevent octave errors and broadband traps.
    """
    fc_grid = np.arange(fc_min, fc_max + 0.5 * step_hz, step_hz)
    pos_orders = [(1.5, 0.8), (2.0, 1.2), (3.0, 1.2), (4.5, 0.7), (6.0, 0.4)]
    neg_orders = [(1.25, 0.5), (2.5, 0.6), (3.5, 0.6)]

    scores = np.zeros((len(fc_grid), pwr_db.shape[1]), dtype=np.float32)

    def _order_peak_matrix(order: float) -> np.ndarray:
        out = np.full((len(fc_grid), pwr_db.shape[1]), -100.0, dtype=np.float32)
        for i, fc in enumerate(fc_grid):
            fo = fc * order
            mask = (freqs >= fo * 0.965) & (freqs <= fo * 1.035)
            if np.any(mask):
                out[i] = np.max(pwr_db[mask, :], axis=0)
        return out

    for order, w in pos_orders:
        scores += w * _order_peak_matrix(order)
    for order, w in neg_orders:
        scores -= w * _order_peak_matrix(order)

    best_idx = np.argmax(scores, axis=0)
    fc_est = fc_grid[best_idx]
    best_score = scores[best_idx, np.arange(pwr_db.shape[1])]
    return fc_est.astype(np.float64), best_score.astype(np.float64)


def extract_orders(
    freqs: np.ndarray,
    pwr_db: np.ndarray,
    fc_est: np.ndarray,
    frame_mask: np.ndarray,
) -> dict[str, Any]:
    """Extract firing orders (rel f0=3*fc) and crank orders (rel 3.0x crank)."""
    idxs = np.where(frame_mask)[0]
    if len(idxs) == 0:
        return {"n_frames": 0, "firing_orders_db_rel_f0": {}, "crank_orders_db_rel_3x": {}}

    f0_vals = 3.0 * fc_est[idxs]
    firing_buf: dict[str, list[float]] = {k: [] for k, _ in FIRING_ORDERS}
    crank_buf: dict[str, list[float]] = {k: [] for k, _ in CRANK_ORDERS}
    noise_buf: list[float] = []

    nf_mask = (freqs >= 1500.0) & (freqs <= 5000.0)
    for ti in idxs:
        fc = float(fc_est[ti])
        f0 = 3.0 * fc
        spec = pwr_db[:, ti]
        noise_buf.append(float(np.median(spec[nf_mask])))
        for label, mult in FIRING_ORDERS:
            target = f0 * mult
            band = (freqs >= target * 0.96) & (freqs <= target * 1.04)
            if np.any(band):
                firing_buf[label].append(float(np.max(spec[band])))
        for label, mult in CRANK_ORDERS:
            target = fc * mult
            band = (freqs >= target * 0.96) & (freqs <= target * 1.04)
            if np.any(band):
                crank_buf[label].append(float(np.max(spec[band])))

    f_med = {k: float(np.median(v)) for k, v in firing_buf.items() if v}
    f_ref = f_med.get("1.0x", 0.0)
    f_rel = {k: round(v - f_ref, 2) for k, v in f_med.items()}

    c_med = {k: float(np.median(v)) for k, v in crank_buf.items() if v}
    c_ref = c_med.get("3.0x_o30", f_ref)
    c_rel = {k: round(v - c_ref, 2) for k, v in c_med.items()}

    return {
        "n_frames": int(len(idxs)),
        "f0_median_hz": round(float(np.median(f0_vals)), 1),
        "f0_p90_hz": round(float(np.percentile(f0_vals, 90)), 1),
        "implied_rpm_median": round(float(np.median(f0_vals) * 20.0), 0),
        "implied_rpm_p90": round(float(np.percentile(f0_vals, 90) * 20.0), 0),
        "noise_floor_1500_5000_rel_f0_db": round(float(np.median(noise_buf)) - f_ref, 2),
        "firing_orders_db_rel_f0": f_rel,
        "crank_orders_db_rel_3x": c_rel,
    }


def compute_spectral_metrics(
    freqs: np.ndarray,
    Zxx: np.ndarray,
    pwr_db: np.ndarray,
    frame_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute band energies (dB rel total RMS), centroid, flatness, formants, and narrowband whine peaks."""
    idxs = np.where(frame_mask)[0]
    P_lin = np.mean(np.abs(Zxx[:, idxs]) ** 2, axis=1)
    tot_power = max(1e-18, float(np.sum(P_lin)))

    bands_db = {}
    for name, lo, hi in SPECTRAL_BANDS:
        m = (freqs >= lo) & (freqs < hi)
        b_pwr = float(np.sum(P_lin[m]))
        bands_db[name] = round(10.0 * math.log10(max(1e-12, b_pwr / tot_power)), 2)

    # Spectral centroid (Hz) across 60 - 16000 Hz
    cent_mask = (freqs >= 60.0) & (freqs <= 16000.0)
    f_c = freqs[cent_mask]
    p_c = P_lin[cent_mask]
    centroid_hz = float(np.sum(f_c * p_c) / max(1e-18, float(np.sum(p_c))))

    # Spectral flatness (Wiener entropy) per frame across 150 - 12000 Hz, then median
    flat_mask = (freqs >= 150.0) & (freqs <= 12000.0)
    P_frames = np.maximum(np.abs(Zxx[flat_mask, :][:, idxs]) ** 2, 1e-18)
    geo_mean = np.exp(np.mean(np.log(P_frames), axis=0))
    arith_mean = np.mean(P_frames, axis=0)
    flatness_frames = geo_mean / np.maximum(arith_mean, 1e-18)

    # Spectral roughness / flux proxy (normalized frame-to-frame L2 spectral flux in 300-8000 Hz)
    flux_mask = (freqs >= 300.0) & (freqs <= 8000.0)
    mag_sub = np.abs(Zxx[flux_mask, :][:, idxs])
    mag_norm = mag_sub / np.maximum(np.linalg.norm(mag_sub, axis=0, keepdims=True), 1e-12)
    flux_vals = np.sqrt(np.sum(np.diff(mag_norm, axis=1) ** 2, axis=0)) if mag_norm.shape[1] > 1 else np.array([0.0])

    # 1/3-octave formant envelope (dB relative to peak band)
    med_spec_db = np.median(pwr_db[:, idxs], axis=1)
    formant_raw: dict[str, float] = {}
    for fc_b in THIRD_OCTAVE_CENTERS:
        bm = (freqs >= fc_b / 1.122) & (freqs <= fc_b * 1.122)
        if np.any(bm):
            formant_raw[f"{fc_b}Hz"] = float(np.mean(med_spec_db[bm]))
    peak_fb = max(formant_raw.values())
    formant_rel = {k: round(v - peak_fb, 2) for k, v in formant_raw.items()}

    # Formant peaks (Hz) in 120 - 5000 Hz
    fb_freqs = np.array([float(k.replace("Hz", "")) for k in formant_rel])
    fb_vals = np.array(list(formant_rel.values()))
    fb_range = (fb_freqs >= 120.0) & (fb_freqs <= 5000.0)
    fpks, _ = signal.find_peaks(fb_vals[fb_range], prominence=1.2)
    formant_peaks_hz = [int(fb_freqs[fb_range][i]) for i in fpks]

    # Narrowband whine peaks (> 1500 Hz) using 90th-percentile spectrum minus local median floor
    p90_spec = np.percentile(pwr_db[:, idxs], 90, axis=1)
    floor_spec = median_filter(p90_spec, size=35)
    prom_spec = p90_spec - floor_spec

    def _top_whine_peaks(lo_hz: float, hi_hz: float, top_n: int = 5) -> list[dict[str, float]]:
        wm = (freqs >= lo_hz) & (freqs <= hi_hz)
        wf = freqs[wm]
        wp = prom_spec[wm]
        ws = p90_spec[wm]
        pks, _ = signal.find_peaks(wp, prominence=2.5, distance=10)
        pks = sorted(pks, key=lambda idx: wp[idx], reverse=True)[:top_n]
        return [
            {
                "freq_hz": round(float(wf[i]), 1),
                "prominence_db": round(float(wp[i]), 2),
                "p90_level_db": round(float(ws[i]), 2),
            }
            for i in pks
        ]

    whine_upper = _top_whine_peaks(1500.0, 3500.0, 4)
    whine_mguk = _top_whine_peaks(3500.0, 7500.0, 5)
    whine_turbo = _top_whine_peaks(7500.0, 14000.0, 5)

    # Mean & peak narrowband tonality (prominence over local median floor) in MGU-K and Turbo bands
    mguk_m = (freqs >= 3500.0) & (freqs < 7500.0)
    turb_m = (freqs >= 7500.0) & (freqs <= 14000.0)
    mguk_max_prom = round(float(np.max(prom_spec[mguk_m])), 2) if np.any(mguk_m) else 0.0
    turb_max_prom = round(float(np.max(prom_spec[turb_m])), 2) if np.any(turb_m) else 0.0

    return {
        "band_energies_db_rel_rms": bands_db,
        "spectral_centroid_hz": round(centroid_hz, 1),
        "spectral_flatness_median": round(float(np.median(flatness_frames)), 5),
        "spectral_flatness_p90": round(float(np.percentile(flatness_frames, 90)), 5),
        "spectral_flux_roughness": round(float(np.median(flux_vals)), 4),
        "formant_peaks_hz": formant_peaks_hz,
        "formant_envelope_db_rel_peak": formant_rel,
        "narrowband_whine_peaks": {
            "upper_1500_3500_hz": whine_upper,
            "mguk_gear_3500_7500_hz": whine_mguk,
            "turbo_ultra_7500_14000_hz": whine_turbo,
            "mguk_max_prominence_db": mguk_max_prom,
            "turbo_max_prominence_db": turb_max_prom,
        },
    }


def analyze_downshift_cadence(
    pcm: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    fc_est: np.ndarray,
    stft_times: np.ndarray,
) -> dict[str, Any]:
    """Detect braking/downshift blip bursts in 300-2200 Hz 5ms RMS envelope."""
    i0, i1 = int(t_start * sr), int(t_end * sr)
    seg = pcm[i0:i1]
    sos = signal.butter(4, [300.0, 2200.0], btype="bandpass", fs=sr, output="sos")
    seg_bp = signal.sosfiltfilt(sos, seg)

    hop_ms = 5.0
    hop_s = max(1, int(sr * hop_ms / 1000.0))
    win_s = max(1, int(sr * 0.015))
    rms = np.array([
        float(np.sqrt(np.mean(seg_bp[j : j + win_s] ** 2)))
        for j in range(0, len(seg_bp) - win_s, hop_s)
    ])
    rms_t = t_start + np.arange(len(rms)) * (hop_ms / 1000.0)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-7))

    # Downshift zones: local RPM/fc dropping OR below 82% of clip p90 fc, with sharp transient spikes
    fc_interp = np.interp(rms_t, stft_times, fc_est)
    dfc_dt = np.gradient(fc_interp, hop_ms / 1000.0)

    # Detect sharp amplitude blips (min distance 100ms = 20 hops, prominence >= 10% of peak)
    peaks, _ = signal.find_peaks(
        rms,
        distance=int(0.10 / (hop_ms / 1000.0)),
        prominence=float(np.percentile(rms, 95)) * 0.11,
    )

    # Filter peaks that occur in braking/deceleration context (dfc_dt < -5 Hz/s in +-0.5s window)
    downshift_peaks: list[int] = []
    half_w = int(0.45 / (hop_ms / 1000.0))
    for pk in peaks:
        lo = max(0, pk - half_w)
        hi = min(len(dfc_dt), pk + half_w)
        if float(np.min(dfc_dt[lo:hi])) < -6.0:
            downshift_peaks.append(int(pk))

    # Group consecutive downshift peaks within 0.45s into braking-zone clusters
    spacings_ms: list[float] = []
    rise_ms_list: list[float] = []
    decay_ms_list: list[float] = []
    sharpness_db_per_10ms: list[float] = []
    clusters = 0

    if downshift_peaks:
        clusters = 1
        for k in range(len(downshift_peaks)):
            pk = downshift_peaks[k]
            if k > 0:
                dt_ms = float(rms_t[pk] - rms_t[downshift_peaks[k - 1]]) * 1000.0
                if dt_ms <= 420.0:
                    spacings_ms.append(dt_ms)
                else:
                    clusters += 1

            # Blip sharpness & rise/decay envelope around peak using local trough baseline
            pk_val = float(rms[pk])
            pk_db = float(rms_db[pk])
            pre_idx = max(0, pk - int(0.06 / (hop_ms / 1000.0)))
            post_idx = min(len(rms) - 1, pk + int(0.12 / (hop_ms / 1000.0)))
            trough_pre_val = float(np.min(rms[pre_idx : pk + 1]))
            trough_post_val = float(np.min(rms[pk : post_idx + 1]))
            # Max 10ms rise slope leading into the blip peak (dB per 10ms)
            rise_window_db = rms_db[pre_idx : pk + 1]
            if len(rise_window_db) >= 3:
                slope_10ms = float(np.max(rise_window_db[2:] - rise_window_db[:-2]))
            else:
                slope_10ms = float(pk_db - rms_db[max(0, pk - 1)])
            sharpness_db_per_10ms.append(max(0.0, slope_10ms))

            # Half-prominence rise & decay times above local trough
            half_rise_lvl = trough_pre_val + 0.5 * max(0.0, pk_val - trough_pre_val)
            half_decay_lvl = trough_post_val + 0.5 * max(0.0, pk_val - trough_post_val)
            r_steps = 0
            for j in range(pk, pre_idx - 1, -1):
                if rms[j] <= half_rise_lvl:
                    break
                r_steps += 1
            d_steps = 0
            for j in range(pk, post_idx + 1):
                if rms[j] <= half_decay_lvl:
                    break
                d_steps += 1
            rise_ms_list.append(r_steps * hop_ms)
            decay_ms_list.append(d_steps * hop_ms)

    return {
        "braking_clusters_detected": int(clusters),
        "total_downshift_blips": int(len(downshift_peaks)),
        "median_inter_blip_spacing_ms": round(float(np.median(spacings_ms)), 1) if spacings_ms else None,
        "p25_p75_spacing_ms": (
            [round(float(np.percentile(spacings_ms, 25)), 1), round(float(np.percentile(spacings_ms, 75)), 1)]
            if spacings_ms
            else None
        ),
        "blip_sharpness_db_per_10ms": round(float(np.median(sharpness_db_per_10ms)), 2) if sharpness_db_per_10ms else None,
        "blip_half_rise_ms": round(float(np.median(rise_ms_list)), 1) if rise_ms_list else None,
        "blip_half_decay_ms": round(float(np.median(decay_ms_list)), 1) if decay_ms_list else None,
        "blip_est_duration_ms": (
            round(float(np.median(rise_ms_list) + np.median(decay_ms_list)), 1)
            if (rise_ms_list and decay_ms_list)
            else None
        ),
    }


def analyze_year(year: str, audio_path: Path) -> dict[str, Any]:
    """Run full acoustic extraction for a single Ferrari pole-lap clip."""
    pcm, sr = decode_audio_mono(audio_path)
    dur_s = len(pcm) / sr
    t_start, t_end, active_end = detect_clean_lap_window(pcm, sr)

    freqs, times, Zxx = signal.stft(
        pcm, fs=sr, nperseg=4096, noverlap=3584, window="hann"
    )
    pwr_db = 20.0 * np.log10(np.maximum(np.abs(Zxx), 1e-8))

    # Track crankshaft fundamental fc across clean lap window
    clean_frame_mask = (times >= t_start) & (times <= t_end)
    fc_est, h_score = track_crank_frequency(freqs, pwr_db)

    # Segment clean lap into:
    #  1) High-RPM sustained (top harmonic frames with f0 >= 495 Hz / ~9900 RPM and low |df0/dt|)
    #  2) Braking / downshift overrun (dfc/dt < -8 Hz/s or lower V6 core energy)
    dt_stft = float(times[1] - times[0])
    dfc_dt = np.gradient(fc_est, dt_stft)
    f0_est = 3.0 * fc_est

    # V6 core energy per frame (180-600 Hz)
    v6_m = (freqs >= 180.0) & (freqs < 600.0)
    v6_frame_db = 10.0 * np.log10(np.maximum(np.sum(np.abs(Zxx[v6_m, :]) ** 2, axis=0), 1e-18))
    v6_med_clean = float(np.median(v6_frame_db[clean_frame_mask]))
    score_p45 = float(np.percentile(h_score[clean_frame_mask], 45))

    high_rpm_mask = (
        clean_frame_mask
        & (f0_est >= 485.0)
        & (np.abs(dfc_dt) <= 25.0)
        & (h_score >= score_p45)
        & (v6_frame_db >= v6_med_clean - 3.0)
    )
    # Fallback if a clip has fewer frames above 485 Hz
    if int(np.sum(high_rpm_mask)) < 250:
        high_rpm_mask = clean_frame_mask & (f0_est >= np.percentile(f0_est[clean_frame_mask], 65)) & (h_score >= score_p45)

    braking_mask = clean_frame_mask & ((dfc_dt <= -10.0) | (v6_frame_db <= v6_med_clean - 3.5))

    orders_high_rpm = extract_orders(freqs, pwr_db, fc_est, high_rpm_mask)
    orders_clean_all = extract_orders(freqs, pwr_db, fc_est, clean_frame_mask)
    orders_braking = extract_orders(freqs, pwr_db, fc_est, braking_mask)

    spec_high_rpm = compute_spectral_metrics(freqs, Zxx, pwr_db, high_rpm_mask)
    spec_clean_all = compute_spectral_metrics(freqs, Zxx, pwr_db, clean_frame_mask)

    downshift = analyze_downshift_cadence(pcm, sr, t_start, t_end, fc_est, times)

    return {
        "year": year,
        "source_file": str(audio_path),
        "sample_rate_hz": sr,
        "duration_sec": round(dur_s, 2),
        "active_end_sec": active_end,
        "clean_window_sec": [t_start, t_end],
        "high_rpm_sustained": {
            "orders": orders_high_rpm,
            "spectral": spec_high_rpm,
        },
        "clean_lap_overall": {
            "orders": orders_clean_all,
            "spectral": spec_clean_all,
        },
        "braking_downshift": {
            "orders": orders_braking,
            "cadence": downshift,
        },
    }


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def derive_f1v6_preset_deltas(
    profiles: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Map measured acoustic deltas (vs 2022) 1-to-1 onto F1V6Synth v4 parameters."""
    base = profiles["2022"]
    b_ord = base["high_rpm_sustained"]["orders"]["crank_orders_db_rel_3x"]
    b_spec = base["high_rpm_sustained"]["spectral"]
    b_bands = b_spec["band_energies_db_rel_rms"]
    b_cad = base["braking_downshift"]["cadence"]
    b_nf = base["high_rpm_sustained"]["orders"]["noise_floor_1500_5000_rel_f0_db"]

    presets: dict[str, Any] = {}
    for yr, prof in profiles.items():
        if yr == "2022":
            presets[yr] = {
                "is_baseline": True,
                "deltas_vs_2022": {},
                "effective_params": F1V6_V4_BASELINE,
            }
            continue

        ord_c = prof["high_rpm_sustained"]["orders"]["crank_orders_db_rel_3x"]
        spec = prof["high_rpm_sustained"]["spectral"]
        bands = spec["band_energies_db_rel_rms"]
        cad = prof["braking_downshift"]["cadence"]
        nf = prof["high_rpm_sustained"]["orders"]["noise_floor_1500_5000_rel_f0_db"]

        # 1) Oscillator gains: scale relative to 2022 using measured dB delta (damped 0.65 exponent for stability)
        osc_map = [
            ("o05", "0.5x_o05"),
            ("o10", "1.0x_o10"),
            ("o15", "1.5x_o15"),
            ("o20", "2.0x_o20"),
            ("o25", "2.5x_o25"),
            ("o30", "3.0x_o30"),
            ("o45", "4.5x_o45"),
            ("o90", "9.0x_o90"),
        ]
        osc_deltas: dict[str, float] = {}
        osc_eff: dict[str, float] = {}
        for synth_key, meas_key in osc_map:
            db_diff = ord_c.get(meas_key, 0.0) - b_ord.get(meas_key, 0.0)
            mult = _clamp(10.0 ** ((db_diff * 0.65) / 20.0), 0.45, 2.25)
            base_g = F1V6_V4_BASELINE["orders_base_gain"][synth_key]
            osc_deltas[synth_key] = round(mult, 3)
            osc_eff[synth_key] = round(base_g * mult, 3)

        # 2) Formant EQ deltas from band energy deltas (dB) vs 2022 (clamped +/- 6 dB)
        d_sub = _clamp((bands["sub_bass_60_180_hz"] - b_bands["sub_bass_60_180_hz"]) * 0.6, -5.5, 5.5)
        d_v6 = _clamp((bands["v6_core_180_600_hz"] - b_bands["v6_core_180_600_hz"]) * 0.7, -4.5, 4.5)
        d_mid = _clamp((bands["mid_exhaust_bark_600_1600_hz"] - b_bands["mid_exhaust_bark_600_1600_hz"]) * 0.75, -6.0, 6.0)
        d_upp = _clamp((bands["upper_exhaust_formant_1600_3500_hz"] - b_bands["upper_exhaust_formant_1600_3500_hz"]) * 0.75, -5.0, 5.0)
        d_cent = spec["spectral_centroid_hz"] - b_spec["spectral_centroid_hz"]
        lp_delta = round(_clamp(d_cent * 0.85 + d_upp * 120.0, -900.0, 1400.0), 0)

        # 3) MGU-K / Turbo whine gains & center frequencies
        d_mguk_db = bands["mguk_gear_whine_3500_7500_hz"] - b_bands["mguk_gear_whine_3500_7500_hz"]
        d_turb_db = bands["turbo_ultra_high_whine_7500_14000_hz"] - b_bands["turbo_ultra_high_whine_7500_14000_hz"]
        # Blend broadband energy delta with narrowband tonal prominence delta (since oscMguk/oscTurbo are tonal oscillators)
        b_whine = b_spec["narrowband_whine_peaks"]
        y_whine = spec["narrowband_whine_peaks"]
        b_tonal = 0.6 * b_whine["mguk_max_prominence_db"] + 0.4 * (
            b_whine["upper_1500_3500_hz"][0]["prominence_db"] if b_whine["upper_1500_3500_hz"] else 0.0
        )
        y_tonal = 0.6 * y_whine["mguk_max_prominence_db"] + 0.4 * (
            y_whine["upper_1500_3500_hz"][0]["prominence_db"] if y_whine["upper_1500_3500_hz"] else 0.0
        )
        d_tonal_db = y_tonal - b_tonal
        elec_mult = _clamp(10.0 ** (((0.55 * d_mguk_db + 0.65 * d_tonal_db) / 20.0)), 0.45, 2.8)
        mguk_peaks = y_whine["mguk_gear_3500_7500_hz"]
        top_mguk_hz = mguk_peaks[0]["freq_hz"] if mguk_peaks else 4000.0
        # Shift MGU-K base frequency toward measured upper/MGU-K whine center if prominent
        mguk_base_delta = round(_clamp((top_mguk_hz - 3800.0) * 0.25, -250.0, 650.0), 0)
        turbo_base_delta = round(_clamp(d_turb_db * 45.0, -350.0, 450.0), 0)

        # 4) Grit / distortion / roughness deltas from spectral flatness & noise floor
        flat_ratio = spec["spectral_flatness_median"] / max(1e-5, b_spec["spectral_flatness_median"])
        nf_diff = nf - b_nf
        grit_mult = _clamp(0.7 + 0.3 * flat_ratio + nf_diff * 0.025, 0.65, 1.45)
        drive_delta = round(_clamp(nf_diff * 0.08 + (flat_ratio - 1.0) * 0.45, -0.7, 0.9), 2)

        # 5) Downshift envelope deltas
        sp_base = b_cad["median_inter_blip_spacing_ms"] or 170.0
        sp_yr = cad["median_inter_blip_spacing_ms"] or sp_base
        spacing_delta = round(_clamp(sp_yr - sp_base, -45.0, 45.0), 1)
        dur_base = b_cad["blip_est_duration_ms"] or 115.0
        dur_yr = cad["blip_est_duration_ms"] or dur_base
        dur_delta = round(_clamp(dur_yr - dur_base, -35.0, 35.0), 1)
        sharp_base = b_cad["blip_sharpness_db_per_10ms"] or 3.0
        sharp_yr = cad["blip_sharpness_db_per_10ms"] or sharp_base
        pitch_bump_delta = round(_clamp((sharp_yr - sharp_base) * 0.004, -0.015, 0.02), 4)

        deltas = {
            "mix_multipliers": {
                "grit": round(grit_mult, 3),
                "exhaust": round(_clamp(10.0 ** ((d_v6 * 0.25) / 20.0), 0.82, 1.18), 3),
            },
            "order_gain_multipliers": osc_deltas,
            "formant_eq_gain_deltas_db": {
                "eqBass_135Hz": round(d_sub, 2),
                "eqGrunt_265Hz": round(d_v6, 2),
                "eqChest_410Hz": round(d_v6 * 0.8, 2),
                "eqScoop_1000Hz": round(d_mid, 2),
                "eqPresence_2700Hz": round(d_upp, 2),
                "exhaustLP_max_hz_delta": lp_delta,
            },
            "shaper_drive_delta": drive_delta,
            "turbo_mguk_deltas": {
                "elec_level_scale": round(elec_mult, 3),
                "mguk_freq_base_hz_delta": mguk_base_delta,
                "turbo_freq_base_hz_delta": turbo_base_delta,
                "mguk_band_db_vs_2022": round(d_mguk_db, 2),
                "turbo_band_db_vs_2022": round(d_turb_db, 2),
            },
            "downshift_envelope_deltas": {
                "blip_spacing_ms_delta": spacing_delta,
                "blip_dur_ms_delta": dur_delta,
                "blip_pitch_bump_delta": pitch_bump_delta,
            },
        }

        eq_b = F1V6_V4_BASELINE["formant_eq"]
        eff = {
            "mix": {
                "master": F1V6_V4_BASELINE["mix"]["master"],
                "exhaust": round(F1V6_V4_BASELINE["mix"]["exhaust"] * deltas["mix_multipliers"]["exhaust"], 3),
                "grit": round(F1V6_V4_BASELINE["mix"]["grit"] * grit_mult, 3),
                "wind": F1V6_V4_BASELINE["mix"]["wind"],
            },
            "orders_base_gain": osc_eff,
            "formant_eq": {
                "eqBass_gain": round(eq_b["eqBass"]["gain"] + d_sub, 2),
                "eqGrunt_gain": round(eq_b["eqGrunt"]["gain"] + d_v6, 2),
                "eqChest_gain": round(eq_b["eqChest"]["gain"] + d_v6 * 0.8, 2),
                "eqScoop_gain": round(eq_b["eqScoop"]["gain"] + d_mid, 2),
                "eqPresence_gain": round(eq_b["eqPresence"]["gain"] + d_upp, 2),
                "exhaustLP_max_hz": round(eq_b["exhaustLP_max_hz"] + lp_delta, 0),
            },
            "shaper_drive": round(F1V6_V4_BASELINE["shaper"]["drive"] + drive_delta, 2),
            "turbo_mguk": {
                "elec_level_scale": round(elec_mult, 3),
                "mguk_freq_base_hz": round(F1V6_V4_BASELINE["turbo_mguk"]["mguk_freq_base_hz"] + mguk_base_delta, 0),
                "turbo_freq_base_hz": round(F1V6_V4_BASELINE["turbo_mguk"]["turbo_freq_base_hz"] + turbo_base_delta, 0),
            },
            "downshift_envelope": {
                "blip_spacing_ms": round(F1V6_V4_BASELINE["downshift_envelope"]["blip_spacing_ms"] + spacing_delta, 1),
                "blip_dur_ms": round(F1V6_V4_BASELINE["downshift_envelope"]["blip_dur_ms"] + dur_delta, 1),
                "blip_pitch_bump": round(F1V6_V4_BASELINE["downshift_envelope"]["blip_pitch_bump"] + pitch_bump_delta, 4),
            },
        }
        presets[yr] = {
            "is_baseline": False,
            "deltas_vs_2022": deltas,
            "effective_params": eff,
        }

    return presets


def main() -> None:
    profiles: dict[str, dict[str, Any]] = {}
    for yr, path in AUDIO_SOURCES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing audio file for {yr}: {path}")
        print(f"Analyzing {yr}: {path.name} ...")
        profiles[yr] = analyze_year(yr, path)

    presets = derive_f1v6_preset_deltas(profiles)

    payload = {
        "schemaVersion": "1.0",
        "baselineReferenceYear": "2022",
        "v6FiringLaw": "f0 = RPM / 20 = 3 * fc (4-stroke V6: 3 firings/rev)",
        "f1V6SynthV4Baseline": F1V6_V4_BASELINE,
        "years": profiles,
        "proposedF1V6SynthPresets": presets,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Ferrari 2022-2026 comparative FFT profiles to {OUTPUT_JSON}\n")

    # Print concise comparative summary table
    print("=== HIGH-RPM SUSTAINED ORDERS (dB rel 1.0x firing f0 = RPM/20) ===")
    hdr = f"{'Year':<5} {'f0(Hz)':>7} {'RPM':>6} {'0.5x':>6} {'1.0x':>6} {'1.5x':>6} {'2.0x':>6} {'3.0x':>6} {'4.0x':>6} {'5.0x':>6} {'6.0x':>6}"
    print(hdr)
    for yr, p in profiles.items():
        o = p["high_rpm_sustained"]["orders"]
        fo = o["firing_orders_db_rel_f0"]
        print(
            f"{yr:<5} {o['f0_median_hz']:7.1f} {o['implied_rpm_median']:6.0f} "
            + " ".join(f"{fo.get(k, float('nan')):6.2f}" for k in ["0.5x", "1.0x", "1.5x", "2.0x", "3.0x", "4.0x", "5.0x", "6.0x"])
        )

    print("\n=== HIGH-RPM SPECTRAL BANDS (dB rel RMS) & DESCRIPTORS ===")
    hdr2 = f"{'Year':<5} {'Sub60-180':>9} {'V6_180-600':>10} {'Mid600-1.6k':>11} {'Upp1.6-3.5k':>11} {'MGU3.5-7.5k':>11} {'Trb7.5-14k':>10} {'Cent(Hz)':>8} {'Flat':>7} {'Blip(ms)':>8}"
    print(hdr2)
    for yr, p in profiles.items():
        sp = p["high_rpm_sustained"]["spectral"]
        b = sp["band_energies_db_rel_rms"]
        cad = p["braking_downshift"]["cadence"]
        blip_ms = cad["median_inter_blip_spacing_ms"] or 0.0
        print(
            f"{yr:<5} "
            f"{b['sub_bass_60_180_hz']:9.2f} "
            f"{b['v6_core_180_600_hz']:10.2f} "
            f"{b['mid_exhaust_bark_600_1600_hz']:11.2f} "
            f"{b['upper_exhaust_formant_1600_3500_hz']:11.2f} "
            f"{b['mguk_gear_whine_3500_7500_hz']:11.2f} "
            f"{b['turbo_ultra_high_whine_7500_14000_hz']:10.2f} "
            f"{sp['spectral_centroid_hz']:8.1f} "
            f"{sp['spectral_flatness_median']:7.4f} "
            f"{blip_ms:8.1f}"
        )


if __name__ == "__main__":
    main()
