"""Quantitative FFT order-tracking, formant envelope, and shift-timing analysis of F1 onboard audio."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from scipy import signal

from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader


def decode_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    """Decode .m4a / .webm to normalized mono float32 PCM using PyAV."""
    container = av.open(str(path))
    stream = container.streams.audio[0]
    sr = int(stream.rate)
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            # Handle both (channels, samples) planar and (samples, channels) packed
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


def analyze(audio_path: Path) -> dict:
    pcm, sr = decode_audio_mono(audio_path)
    dur_s = len(pcm) / sr
    print(f"Decoded {audio_path.name}: {dur_s:.2f}s @ {sr} Hz ({len(pcm):,} samples)")

    # Load Leclerc 2022 Bahrain Q pole lap telemetry
    loader = FastF1Loader(PATHS.cache_dir)
    sess = loader.load_session(2022, "Bahrain", "Q", telemetry=True)
    lap = sess.laps.pick_drivers("LEC").pick_fastest()
    tel = lap.get_telemetry().copy()
    tel["t_sec"] = pd.to_timedelta(tel["Time"]).dt.total_seconds()
    tel["t_sec"] = tel["t_sec"] - float(tel["t_sec"].iloc[0])
    tel["Speed"] = pd.to_numeric(tel["Speed"], errors="coerce")
    tel["RPM"] = pd.to_numeric(tel["RPM"], errors="coerce")
    tel["Throttle"] = pd.to_numeric(tel["Throttle"], errors="coerce").fillna(0.0)
    tel["BrakeNum"] = tel["Brake"].astype("boolean").fillna(False).astype(int)
    tel["nGear"] = pd.to_numeric(tel["nGear"], errors="coerce").fillna(0).astype(int)
    tel = tel.dropna(subset=["t_sec", "Speed", "RPM"]).reset_index(drop=True)

    # Compute high-resolution STFT over the racing lap (10s to 110s, avoiding intro & outro)
    nperseg = 4096
    noverlap = 3584  # ~10.6ms hop at 48kHz
    freqs, times, Zxx = signal.stft(pcm, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    mag = np.abs(Zxx)
    pwr_db = 20.0 * np.log10(np.maximum(mag, 1e-8))

    # 1. Auto-align audio time offset against telemetry RPM by maximizing energy along 3*RPM/60 + 1.5*RPM/60!
    tel_t = tel["t_sec"].to_numpy(dtype=float)
    tel_rpm = tel["RPM"].to_numpy(dtype=float)
    tel_thr = tel["Throttle"].to_numpy(dtype=float)
    tel_brk = tel["BrakeNum"].to_numpy(dtype=int)

    # Scan candidate offsets where lap t=0 occurs in audio (between 8.0s and 24.0s)
    best_off = 14.0
    best_score = -1e18
    # Focus on first 60s of lap (clean driving, avoiding porpoising at ~70-80s)
    eval_t = np.arange(2.0, 62.0, 0.25)
    eval_rpm = np.interp(eval_t, tel_t, tel_rpm)
    eval_f3 = (eval_rpm / 60.0) * 3.0

    for off in np.arange(8.0, 24.0, 0.1):
        a_t = eval_t + off
        t_idx = np.clip(np.searchsorted(times, a_t), 0, len(times) - 1)
        f_idx = np.clip(np.searchsorted(freqs, eval_f3), 1, len(freqs) - 2)
        # Sum narrowband peak power around expected 3x firing frequency
        sc = float(
            np.mean(
                np.maximum.reduce(
                    [pwr_db[f_idx - 1, t_idx], pwr_db[f_idx, t_idx], pwr_db[f_idx + 1, t_idx]]
                )
            )
        )
        if sc > best_score:
            best_score = sc
            best_off = float(off)

    # Refine offset to 0.02s precision
    for off in np.arange(best_off - 0.3, best_off + 0.3, 0.02):
        a_t = eval_t + off
        t_idx = np.clip(np.searchsorted(times, a_t), 0, len(times) - 1)
        f_idx = np.clip(np.searchsorted(freqs, eval_f3), 1, len(freqs) - 2)
        sc = float(
            np.mean(
                np.maximum.reduce(
                    [pwr_db[f_idx - 1, t_idx], pwr_db[f_idx, t_idx], pwr_db[f_idx + 1, t_idx]]
                )
            )
        )
        if sc > best_score:
            best_score = sc
            best_off = float(off)

    print(f"Auto-aligned lap S/F offset in audio: t_audio = t_lap + {best_off:.2f}s (score={best_score:.2f} dB)")

    # 2. Extract crankshaft order amplitudes across 3 clean regimes (excluding porpoising window 79-85s in audio!)
    orders = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 9.0]
    lap_times_grid = np.arange(1.0, 88.0, 0.08)
    rpm_g = np.interp(lap_times_grid, tel_t, tel_rpm)
    thr_g = np.interp(lap_times_grid, tel_t, tel_thr)
    brk_g = np.interp(lap_times_grid, tel_t, tel_brk)
    spd_g = np.interp(lap_times_grid, tel_t, tel["Speed"].to_numpy(dtype=float))
    aud_t_g = lap_times_grid + best_off

    # Exclude intro (<10.5s), outro (>109s), and porpoising (79.5s-84.5s in audio)
    clean_mask = (aud_t_g >= 10.5) & (aud_t_g <= 109.0) & ~((aud_t_g >= 79.5) & (aud_t_g <= 84.5))

    regimes = {
        "full_throttle_high_rpm": clean_mask & (thr_g >= 95) & (rpm_g >= 10500),
        "full_throttle_low_rpm": clean_mask & (thr_g >= 85) & (rpm_g <= 9500),
        "braking_overrun": clean_mask & (thr_g <= 15) & (brk_g >= 0.5),
    }

    order_results: dict[str, dict[str, float]] = {}
    for rname, rmask in regimes.items():
        idxs = np.where(rmask)[0]
        if len(idxs) == 0:
            continue
        order_db: dict[str, list[float]] = {f"{o:.1f}x": [] for o in orders}
        broadband_db: list[float] = []
        for i in idxs:
            ti = int(np.clip(np.searchsorted(times, aud_t_g[i]), 0, len(times) - 1))
            fc = rpm_g[i] / 60.0
            spec = pwr_db[:, ti]
            # Local noise floor estimate (median between 1500 and 5000 Hz)
            nf_mask = (freqs >= 1500) & (freqs <= 5000)
            broadband_db.append(float(np.median(spec[nf_mask])))
            for o in orders:
                fo = fc * o
                band = (freqs >= fo * 0.96) & (freqs <= fo * 1.04)
                if np.any(band):
                    order_db[f"{o:.1f}x"].append(float(np.max(spec[band])))

        med_orders = {k: float(np.median(v)) for k, v in order_db.items() if v}
        ref = med_orders.get("3.0x", 0.0)
        rel_orders = {k: round(v - ref, 2) for k, v in med_orders.items()}
        rel_orders["noise_floor_rel_3x"] = round(float(np.median(broadband_db)) - ref, 2)
        rel_orders["n_frames"] = int(len(idxs))
        order_results[rname] = rel_orders

    print("\n=== MEASURED CRANKSHAFT ORDER AMPLITUDES (dB RELATIVE TO 3.0x V6 FIRING ORDER) ===")
    print(pd.DataFrame(order_results).to_string())

    # 3. Measure overall spectral formant envelope (third-octave bands 63 Hz -> 8000 Hz) on clean full-throttle driving
    ft_mask = clean_mask & (thr_g >= 90)
    ft_ti = np.clip(np.searchsorted(times, aud_t_g[ft_mask]), 0, len(times) - 1)
    mean_spec_db = np.median(pwr_db[:, ft_ti], axis=1)
    band_centers = [63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000]
    formant_bands = {}
    for fc_b in band_centers:
        bm = (freqs >= fc_b / 1.122) & (freqs <= fc_b * 1.122)
        if np.any(bm):
            formant_bands[f"{fc_b}Hz"] = round(float(np.mean(mean_spec_db[bm])), 1)
    peak_band_db = max(formant_bands.values())
    formant_rel = {k: round(v - peak_band_db, 1) for k, v in formant_bands.items()}
    print("\n=== SPECTRAL ENVELOPE / FORMANT PROFILE (dB RELATIVE TO PEAK BAND, FULL THROTTLE) ===")
    for k, v in formant_rel.items():
        bar = "#" * max(0, int((v + 45) / 1.5))
        print(f"  {k:>6s}: {v:+5.1f} dB  {bar}")

    # 4. Measure real braking downshift blip spacing & RMS dynamics around T1 braking (audio 22.0s - 26.0s)
    # Use 5ms RMS envelope to detect real individual downshift barks!
    hop_ms = 5
    hop_s = int(sr * hop_ms / 1000)
    win_s = int(sr * 0.015)
    t1_lo, t1_hi = int(21.5 * sr), int(26.5 * sr)
    seg = pcm[t1_lo:t1_hi]
    # Bandpass 300-2200 Hz where downshift barks pop cleanly
    sos = signal.butter(4, [300, 2200], btype="bandpass", fs=sr, output="sos")
    seg_bp = signal.sosfiltfilt(sos, seg)
    rms = np.array([np.sqrt(np.mean(seg_bp[i : i + win_s] ** 2)) for i in range(0, len(seg_bp) - win_s, hop_s)])
    rms_t = 21.5 + np.arange(len(rms)) * (hop_ms / 1000.0)
    peaks, props = signal.find_peaks(rms, distance=int(0.11 / (hop_ms / 1000.0)), prominence=np.max(rms) * 0.12)
    peak_times = [round(float(rms_t[p]), 3) for p in peaks]
    spacings_ms = [round((peak_times[i + 1] - peak_times[i]) * 1000, 0) for i in range(len(peak_times) - 1)]
    print(f"\n=== T1 HEAVY BRAKING DOWNSHIFT BLIPS (21.5s–26.5s) ===")
    print(f"  Detected blip times (s): {peak_times}")
    print(f"  Inter-blip spacings (ms): {spacings_ms}")

    summary = {
        "sampleRate": sr,
        "alignedOffsetSec": round(best_off, 2),
        "orderAmplitudesDbRel3x": order_results,
        "formantEnvelopeDbRelPeak": formant_rel,
        "t1DownshiftBlipTimesSec": peak_times,
        "t1DownshiftSpacingsMs": spacings_ms,
    }
    out = PATHS.root / "artifacts" / "ferrari_066_7_fft_profile.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved measured acoustic profile to {out}")
    return summary


if __name__ == "__main__":
    analyze(PATHS.root / "videoplayback.m4a")
