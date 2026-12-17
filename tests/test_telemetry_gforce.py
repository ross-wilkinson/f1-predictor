"""Unit tests for the Two-Stage Spatial Quartic Spline + 1D TV + Firm/SCAD L1 G-force estimator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from f1_predictor.telemetry.exporter import (
    G_ACCEL,
    _apply_sparse_threshold,
    _tv_denoise_1d,
    estimate_gforces_spatial_tv,
)


def _tv_kkt_violation(y: np.ndarray, x: np.ndarray, weight: float) -> float:
    """Compute maximum KKT optimality residual for 0.5*||x-y||^2 + weight*TV(x)."""
    u = np.cumsum(x - y)
    end_viol = abs(float(u[-1]))
    u_int = u[:-1]
    box_viol = float(np.max(np.maximum(np.abs(u_int) - weight, 0.0))) if len(u_int) else 0.0
    dx = np.diff(x)
    pos_viol = float(np.max(np.abs(u_int[dx > 1e-10] - weight))) if np.any(dx > 1e-10) else 0.0
    neg_viol = float(np.max(np.abs(u_int[dx < -1e-10] + weight))) if np.any(dx < -1e-10) else 0.0
    return max(end_viol, box_viol, pos_viol, neg_viol)


def test_condat_tv_1d_exact_kkt_optimality():
    rng = np.random.default_rng(123)
    for _ in range(50):
        n = int(rng.integers(3, 150))
        y = rng.normal(0.0, 2.5, size=n)
        if n > 8:
            y[n // 3 : 2 * n // 3] += rng.uniform(-6.0, 6.0)
        weight = float(rng.uniform(0.05, 2.5))
        x = _tv_denoise_1d(y, weight)
        assert _tv_kkt_violation(y, x, weight) < 1e-10

    assert np.allclose(_tv_denoise_1d(np.array([1.0, 3.0]), 0.0), [1.0, 3.0])
    assert np.allclose(_tv_denoise_1d(np.array([4.2]), 1.0), [4.2])


def test_straight_line_with_gps_noise_snaps_to_exact_zero_glat():
    rng = np.random.default_rng(42)
    t_raw = np.linspace(0.0, 20.0, 84)  # ~4.2 Hz raw GPS
    v_mps = 80.0
    x_m = v_mps * t_raw + rng.normal(0.0, 0.35, size=len(t_raw))
    y_m = rng.normal(0.0, 0.35, size=len(t_raw))
    speed_kmh = np.full_like(t_raw, v_mps * 3.6)
    t_grid = np.arange(0.0, 20.0, 0.04)

    ax_g, ay_g, g_res = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_m,
        y_pos=y_m,
        t_spd=t_raw,
        speed_kmh=speed_kmh,
    )
    assert float(np.max(np.abs(ay_g))) < 1e-6
    assert float(np.max(np.abs(ax_g))) < 1e-6
    assert np.allclose(g_res, np.hypot(ax_g, ay_g), atol=1e-12)


def test_constant_speed_circular_arc_recovery_and_unbiased_firm_mode():
    # v = 50 m/s, R = 100 m -> exact centripetal lateral acceleration = 25 / 9.80665 = 2.54929 g
    v_mps = 50.0
    radius_m = 100.0
    expected_g = (v_mps**2 / radius_m) / G_ACCEL  # ~2.54929 g
    t_raw = np.linspace(0.0, 5.0, 45)  # ~9 Hz / 250 m arc
    theta = (v_mps * t_raw) / radius_m
    speed_kmh = np.full_like(t_raw, v_mps * 3.6)
    t_grid = np.arange(0.0, 5.0, 0.04)

    # CCW (left turn -> negative ay_g under Telemetry Theatre sign convention)
    x_ccw = radius_m * np.cos(theta)
    y_ccw = radius_m * np.sin(theta)
    ax_firm, ay_firm, gres_firm = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_ccw,
        y_pos=y_ccw,
        t_spd=t_raw,
        speed_kmh=speed_kmh,
        threshold_mode="firm",
    )
    rel_err_max = float(np.max(np.abs(np.abs(ay_firm) - expected_g)) / expected_g)
    rel_err_mean = float(abs(np.mean(np.abs(ay_firm)) - expected_g) / expected_g)
    assert rel_err_max < 0.03
    assert rel_err_mean < 0.005
    assert np.all(ay_firm < 0.0)  # CCW left turn -> negative ay_g
    assert np.allclose(gres_firm, np.hypot(ax_firm, ay_firm), atol=1e-12)

    # CW (right turn -> positive ay_g) & decimeter coordinate scale invariance (10x coordinates)
    x_cw_dm = 10.0 * radius_m * np.cos(-theta)
    y_cw_dm = 10.0 * radius_m * np.sin(-theta)
    dist_m = v_mps * t_raw
    _, ay_cw, _ = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_cw_dm,
        y_pos=y_cw_dm,
        t_spd=t_raw,
        speed_kmh=speed_kmh,
        t_dist=t_raw,
        distance_m=dist_m,
        threshold_mode="firm",
    )
    assert np.all(ay_cw > 0.0)
    assert np.allclose(ay_cw, -ay_firm, atol=1e-3)

    # Soft thresholding shrinks peak downward by ~lam_l1_lat, whereas Firm has zero shrinkage bias
    _, ay_soft, _ = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_ccw,
        y_pos=y_ccw,
        t_spd=t_raw,
        speed_kmh=speed_kmh,
        threshold_mode="soft",
        lam_l1_lat=0.22,
    )
    assert float(np.mean(np.abs(ay_soft))) == pytest.approx(expected_g - 0.22, abs=0.03)
    assert float(np.mean(np.abs(ay_firm))) > float(np.mean(np.abs(ay_soft))) + 0.18


def test_step_braking_onset_minimal_prebrake_bleed_and_exact_resultant():
    # Straight cruise at 300 km/h until t = 5.0 s, then sharp -4.5 g braking step
    t_raw = np.linspace(0.0, 9.0, 46)  # ~5 Hz
    v0 = 300.0 / 3.6
    decel = 4.5 * G_ACCEL
    v_mps = np.where(t_raw <= 5.0, v0, np.maximum(15.0, v0 - decel * (t_raw - 5.0)))
    x_m = np.concatenate([[0.0], np.cumsum(0.5 * (v_mps[:-1] + v_mps[1:]) * np.diff(t_raw))])
    # Slight right-hand curve during braking so both components are active
    y_m = np.where(t_raw > 5.0, -0.02 * (x_m - x_m[np.searchsorted(t_raw, 5.0)]) ** 2, 0.0)
    t_grid = np.arange(0.0, 9.0, 0.04)

    ax_g, ay_g, g_res = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_m,
        y_pos=y_m,
        t_spd=t_raw,
        speed_kmh=v_mps * 3.6,
        threshold_mode="firm",
    )

    # Compare pre-brake bleed well before onset (t <= 4.65s) against symmetric Gaussian derivative
    v_grid = np.interp(t_grid, t_raw, v_mps)
    ax_gauss = gaussian_filter1d(np.gradient(v_grid, t_grid) / G_ACCEL, sigma=6.0)
    pre_window = (t_grid >= 4.2) & (t_grid <= 4.65)
    assert float(np.max(np.abs(ax_g[pre_window]))) < 0.05
    assert float(np.max(np.abs(ax_g[pre_window]))) < float(np.max(np.abs(ax_gauss[pre_window])))

    # Resultant vector identity must hold exactly after Stage 2 post-processing
    assert np.allclose(g_res, np.hypot(ax_g, ay_g), atol=1e-12)
    # Braking plateau reaches ~ -4.5 g unbiased
    plateau = (t_grid >= 5.4) & (t_grid <= 6.2)
    assert float(np.median(ax_g[plateau])) == pytest.approx(-4.5, abs=0.25)


def test_threshold_modes_validation_and_gps_glitch_robustness():
    with pytest.raises(ValueError, match="Unsupported threshold_mode"):
        _apply_sparse_threshold(np.array([1.0, 2.0]), 0.2, threshold_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gamma must be > 1.0"):
        _apply_sparse_threshold(np.array([1.0, 2.0]), 0.2, threshold_mode="firm", gamma=1.0)

    # Stalled duplicate points + 1 backward GPS packet glitch + grid extending past t_pos bounds
    t_raw = np.linspace(0.2, 10.0, 42)
    v_mps = 60.0
    x_m = v_mps * t_raw
    y_m = np.zeros_like(x_m)
    # Inject stalled duplicate and backward teleport glitch
    x_m[15] = x_m[14]
    x_m[25] = x_m[22] - 15.0
    t_grid = np.arange(0.0, 10.3, 0.04)  # Extends beyond [0.2, 10.0]

    ax_g, ay_g, g_res = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_raw,
        x_pos=x_m,
        y_pos=y_m,
        t_spd=t_raw,
        speed_kmh=np.full_like(t_raw, v_mps * 3.6),
    )
    assert np.all(np.isfinite(ax_g))
    assert np.all(np.isfinite(ay_g))
    assert np.all(np.isfinite(g_res))
    assert float(np.max(np.abs(ay_g))) < 1e-6
