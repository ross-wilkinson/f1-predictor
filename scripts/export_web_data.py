"""Export real FastF1/OpenF1 telemetry, XY track maps, model weights, and LOYO OOF predictions for the web UI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader
from f1_predictor.features.corners import classify_corner_speed, extract_corner_and_speed_features
from f1_predictor.models import PooledInteractionModel, WithinTrackModel, evaluate_models_loyo


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), 4)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if pd.isna(v):
        return None
    return str(v)


def _extract_circuit_maps(loader: FastF1Loader) -> dict[str, dict[str, Any]]:
    """Extract real normalized XY track outline, speed trace, and classified corners from cached 2022 FastF1."""
    circuit_events = [
        ("bahrain", 2022, "Bahrain", "Bahrain International Circuit", "Sakhir, Bahrain"),
        ("monaco", 2022, "Monaco", "Circuit de Monaco", "Monte Carlo, Monaco"),
        ("austria", 2022, "Austria", "Red Bull Ring", "Spielberg, Austria"),
        ("silverstone", 2022, "Silverstone", "Silverstone Circuit", "Silverstone, UK"),
        ("monza", 2022, "Monza", "Autodromo Nazionale Monza", "Monza, Italy"),
    ]
    maps: dict[str, dict[str, Any]] = {}

    for ckey, year, ev, full_name, city in circuit_events:
        sess = loader.load_session(year, ev, "FP3" if ckey != "austria" else "FP1", telemetry=True)
        corners_df, track_len = loader.extract_circuit_corners(sess)
        drv_tel = loader.extract_driver_representative_telemetry(sess, top_n_laps=1)
        corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)
        cat = corner_res.corner_catalog

        # Fastest lap position + car data for true 2D track outline + speed trace
        fastest = sess.laps.pick_fastest()
        pos = fastest.get_pos_data()
        car = fastest.get_car_data().add_distance()

        # Merge telemetry (Speed + X, Y + Distance) cleanly via get_telemetry()
        tel = fastest.get_telemetry()
        tel = tel.dropna(subset=["X", "Y", "Distance", "Speed"]).reset_index(drop=True)

        # Downsample outline to ~220 crisp points for silky SVG rendering
        step_xy = max(1, len(tel) // 220)
        sub_xy = tel.iloc[::step_xy].copy()

        # Normalize X, Y into [40, 560] x [40, 360] preserving exact aspect ratio
        xs = sub_xy["X"].to_numpy(dtype=float)
        ys = sub_xy["Y"].to_numpy(dtype=float)
        # Include corners in bounds so markers align with pixel perfection
        c_xs = cat["X"].dropna().to_numpy(dtype=float) if "X" in cat.columns else xs
        c_ys = cat["Y"].dropna().to_numpy(dtype=float) if "Y" in cat.columns else ys
        min_x, max_x = float(min(xs.min(), c_xs.min())), float(max(xs.max(), c_xs.max()))
        min_y, max_y = float(min(ys.min(), c_ys.min())), float(max(ys.max(), c_ys.max()))

        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        pad = 38.0
        w, h = 600.0 - 2 * pad, 380.0 - 2 * pad
        scale = min(w / span_x, h / span_y)
        off_x = pad + (w - span_x * scale) / 2.0
        off_y = pad + (h - span_y * scale) / 2.0

        def to_svg(x_val: float, y_val: float) -> tuple[float, float]:
            sx = off_x + (x_val - min_x) * scale
            # Invert Y for SVG coordinate space
            sy = 380.0 - (off_y + (y_val - min_y) * scale)
            return round(sx, 1), round(sy, 1)

        track_points = []
        for _, row in sub_xy.iterrows():
            sx, sy = to_svg(float(row["X"]), float(row["Y"]))
            spd = float(row["Speed"])
            track_points.append(
                {
                    "x": sx,
                    "y": sy,
                    "d": round(float(row["Distance"]), 1),
                    "speed": round(spd, 1),
                    "throttle": round(float(row.get("Throttle", 0.0)), 0),
                    "brake": 1 if bool(row.get("Brake", False)) else 0,
                }
            )

        # Speed trace sampled to ~160 points along Distance for Recharts
        step_tr = max(1, len(car) // 160)
        trace_points = []
        for _, row in car.iloc[::step_tr].iterrows():
            trace_points.append(
                {
                    "distance": round(float(row["Distance"]), 0),
                    "speed": round(float(row["Speed"]), 1),
                    "throttle": round(float(row.get("Throttle", 0.0)), 0),
                    "brake": 100 if bool(row.get("Brake", False)) else 0,
                }
            )

        # True 100% lap-distance breakdown across all 4 speed regimes (matches Track Map & Telemetry legend 1:1)
        car_d = pd.to_numeric(car["Distance"], errors="coerce").to_numpy(dtype=float)
        car_s = pd.to_numeric(car["Speed"], errors="coerce").to_numpy(dtype=float)
        valid_ds = np.isfinite(car_d) & np.isfinite(car_s)
        car_d, car_s = car_d[valid_ds], car_s[valid_ds]
        dd = np.diff(car_d, prepend=car_d[0]) if len(car_d) > 1 else np.ones_like(car_d)
        dd = np.clip(dd, 0.0, 250.0)
        tot_d = float(dd.sum()) if float(dd.sum()) > 0 else 1.0
        pct_slow_dist = float(dd[car_s < 130.0].sum()) / tot_d
        pct_med_dist = float(dd[(car_s >= 130.0) & (car_s <= 210.0)].sum()) / tot_d
        pct_fast_dist = float(dd[(car_s > 210.0) & (car_s <= 275.0)].sum()) / tot_d
        pct_straight_dist = float(dd[car_s > 275.0].sum()) / tot_d

        corners_list = []
        for _, crow in cat.iterrows():
            cx_raw = crow.get("X")
            cy_raw = crow.get("Y")
            if pd.notna(cx_raw) and pd.notna(cy_raw):
                sx, sy = to_svg(float(cx_raw), float(cy_raw))
            else:
                sx, sy = 300.0, 190.0
            med_spd = float(crow["median_apex_speed_kmh"]) if pd.notna(crow.get("median_apex_speed_kmh")) else 150.0
            regime = str(crow["regime"]) if pd.notna(crow.get("regime")) else classify_corner_speed(med_spd)
            corners_list.append(
                {
                    "id": str(crow["CornerId"]),
                    "number": int(crow["Number"]),
                    "distance": round(float(crow["Distance"]), 1),
                    "entryDistance": round(float(crow.get("entry_distance_m", float(crow["Distance"]) - 50.0)), 1),
                    "exitDistance": round(float(crow.get("exit_distance_m", float(crow["Distance"]) + 50.0)), 1),
                    "medianApexSpeed": round(med_spd, 1),
                    "regime": regime,
                    "x": sx,
                    "y": sy,
                }
            )

        fp_clean = {k: _clean_val(v) for k, v in corner_res.track_fingerprint.items()}
        fp_clean.update(
            {
                "pct_slow_distance": round(pct_slow_dist, 4),
                "pct_medium_distance": round(pct_med_dist, 4),
                "pct_fast_distance": round(pct_fast_dist, 4),
                "pct_straight_distance": round(pct_straight_dist, 4),
            }
        )

        maps[ckey] = {
            "circuitKey": ckey,
            "name": full_name,
            "shortName": ckey.title(),
            "location": city,
            "trackLengthM": round(float(track_len), 0),
            "fastestLapDriver": str(fastest["Driver"]),
            "fingerprint": fp_clean,
            "outline": track_points,
            "speedTrace": trace_points,
            "corners": corners_list,
        }
    return maps


def export_all() -> Path:
    df = pd.read_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet")
    loader = FastF1Loader(PATHS.cache_dir)

    print("1/4 Extracting real circuit SVG track maps and speed traces...")
    circuits = _extract_circuit_maps(loader)

    print("2/4 Running LOYO cross-validation for Qualifying, Race (Pre-Quali), and Race (Post-Quali)...")
    q_bt = evaluate_models_loyo(df, target_kind="quali", min_circuit_samples=25)
    r_bt = evaluate_models_loyo(df, target_kind="race", min_circuit_samples=25)
    rpq_bt = evaluate_models_loyo(df, target_kind="race_post_quali", min_circuit_samples=25)

    print("3/4 Fitting final Within-Track & Pooled Interaction models for weight inspection...")
    wt_q_en = WithinTrackModel(target_kind="quali", regularizer="elasticnet", min_circuit_samples=25).fit(df)
    wt_q_ri = WithinTrackModel(target_kind="quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_r_ri = WithinTrackModel(target_kind="race", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_rpq_ri = WithinTrackModel(target_kind="race_post_quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    pi_q_ri = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(df)
    pi_q_en = PooledInteractionModel(target_kind="quali", regularizer="elasticnet").fit(df)
    pi_r_ri = PooledInteractionModel(target_kind="race", regularizer="ridge").fit(df)
    pi_rpq_ri = PooledInteractionModel(target_kind="race_post_quali", regularizer="ridge").fit(df)

    # Merge OOF predictions onto the full driver-weekend rows so UI shows genuine out-of-sample predictions!
    q_pred_cols = [c for c in q_bt.oof_predictions.columns if c.startswith("pred_")]
    r_pred_cols = [c for c in r_bt.oof_predictions.columns if c.startswith("pred_")]
    rpq_pred_cols = [c for c in rpq_bt.oof_predictions.columns if c.startswith("pred_")]

    q_oof = q_bt.oof_predictions[["year", "circuit_key", "Driver"] + q_pred_cols].rename(
        columns={c: f"quali_{c}" for c in q_pred_cols}
    )
    r_oof = r_bt.oof_predictions[["year", "circuit_key", "Driver"] + r_pred_cols].rename(
        columns={c: f"race_{c}" for c in r_pred_cols}
    )
    rpq_oof = rpq_bt.oof_predictions[["year", "circuit_key", "Driver"] + rpq_pred_cols].rename(
        columns={c: f"racepq_{c}" for c in rpq_pred_cols}
    )
    merged = (
        df.merge(q_oof, on=["year", "circuit_key", "Driver"], how="left")
        .merge(r_oof, on=["year", "circuit_key", "Driver"], how="left")
        .merge(rpq_oof, on=["year", "circuit_key", "Driver"], how="left")
    )

    # Group weekends cleanly
    weekends = []
    for (year, ckey), grp in merged.groupby(["year", "circuit_key"], sort=True):
        drivers = []
        for _, row in grp.iterrows():
            drivers.append(
                {
                    "driver": str(row["Driver"]),
                    "team": str(row.get("Team", "")),
                    "qualiPaceDelta": _clean_val(row.get("quali_pace_delta")),
                    "bestLapDelta": _clean_val(row.get("best_lap_delta")),
                    "theoreticalBestDelta": _clean_val(row.get("theoretical_best_delta")),
                    "s1Delta": _clean_val(row.get("s1_delta")),
                    "s2Delta": _clean_val(row.get("s2_delta")),
                    "s3Delta": _clean_val(row.get("s3_delta")),
                    "slowCornerDelta": _clean_val(row.get("slow_corner_delta")),
                    "mediumCornerDelta": _clean_val(row.get("medium_corner_delta")),
                    "fastCornerDelta": _clean_val(row.get("fast_corner_delta")),
                    "speedTrapDelta": _clean_val(row.get("speed_trap_delta")),
                    "topSpeedDelta": _clean_val(row.get("top_speed_delta")),
                    "fullThrottleDelta": _clean_val(row.get("full_throttle_pct_delta")),
                    "longRunPaceDelta": _clean_val(row.get("long_run_pace_delta")),
                    "tireDegSlopeDelta": _clean_val(row.get("tire_deg_slope_delta")),
                    "longRunConsistencyDelta": _clean_val(row.get("long_run_consistency_delta")),
                    "totalFpLaps": _clean_val(row.get("total_fp_laps")),
                    "totalLongRunLaps": _clean_val(row.get("total_long_run_laps")),
                    "actualQualiTimeDelta": _clean_val(row.get("quali_time_delta")),
                    "actualQualiPos": _clean_val(row.get("quali_position")),
                    "actualRacePos": _clean_val(row.get("race_position")),
                    "raceStatus": _clean_val(row.get("race_status")),
                    "qualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("quali_pred_team_prior_baseline")),
                        "fp_pace_baseline": _clean_val(row.get("quali_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("quali_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("quali_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("quali_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("quali_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("quali_pred_pooled_interaction_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("quali_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("quali_pred_global_gbr")),
                    },
                    "racePreds": {
                        "team_prior_baseline": _clean_val(row.get("race_pred_team_prior_baseline")),
                        "fp_pace_baseline": _clean_val(row.get("race_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("race_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("race_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("race_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("race_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("race_pred_pooled_interaction_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("race_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("race_pred_global_gbr")),
                    },
                    "racePostQualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("racepq_pred_team_prior_baseline")),
                        "quali_grid_baseline": _clean_val(row.get("racepq_pred_quali_grid_baseline")),
                        "global_pace_ridge": _clean_val(row.get("racepq_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("racepq_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("racepq_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("racepq_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("racepq_pred_pooled_interaction_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("racepq_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("racepq_pred_global_gbr")),
                    },
                }
            )
        weekends.append(
            {
                "id": f"{int(year)}-{ckey}",
                "year": int(year),
                "circuitKey": str(ckey),
                "eventName": str(grp["event_name"].iloc[0]),
                "weekendFormat": str(grp["weekend_format"].iloc[0]),
                "sessionsUsed": str(grp["sessions_used"].iloc[0]).split(",")
                if pd.notna(grp["sessions_used"].iloc[0])
                else [],
                "drivers": drivers,
            }
        )

    # Extract standardized circuit weights for heatmap + interactive sliders
    def df_to_weight_records(wdf: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for feat, row in wdf.iterrows():
            rec: dict[str, Any] = {"feature": str(feat)}
            for col in wdf.columns:
                rec[str(col)] = _clean_val(row[col])
            out.append(rec)
        return out

    # Effective pooled interaction slopes per circuit
    pooled_eff_by_circuit: dict[str, dict[str, float | None]] = {}
    for ckey, cinfo in circuits.items():
        fp = {k: float(v) for k, v in cinfo["fingerprint"].items() if v is not None}
        eff = pi_q_ri.effective_circuit_weights(fp)
        pooled_eff_by_circuit[ckey] = {str(k): _clean_val(v) for k, v in eff.items()}

    payload = {
        "meta": {
            "totalRows": int(len(df)),
            "totalWeekends": int(len(weekends)),
            "years": sorted(int(y) for y in df["year"].unique()),
            "circuits": sorted(str(c) for c in df["circuit_key"].unique()),
        },
        "circuits": circuits,
        "weekends": weekends,
        "backtest": {
            "qualiSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in q_bt.summary_table.to_dict(orient="records")
            ],
            "raceSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in r_bt.summary_table.to_dict(orient="records")
            ],
            "racePostQualiSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in rpq_bt.summary_table.to_dict(orient="records")
            ],
            "qualiPerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in q_bt.per_weekend_metrics.to_dict(orient="records")
            ],
            "racePerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in r_bt.per_weekend_metrics.to_dict(orient="records")
            ],
            "racePostQualiPerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in rpq_bt.per_weekend_metrics.to_dict(orient="records")
            ],
        },
        "weights": {
            "withinTrackQualiRidge": df_to_weight_records(wt_q_ri.get_all_circuit_weights()),
            "withinTrackQualiElasticNet": df_to_weight_records(wt_q_en.get_all_circuit_weights()),
            "withinTrackRaceRidge": df_to_weight_records(wt_r_ri.get_all_circuit_weights()),
            "withinTrackRacePostQualiRidge": df_to_weight_records(wt_rpq_ri.get_all_circuit_weights()),
            "pooledQualiRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_q_ri.get_coefficients().items()
            ],
            "pooledQualiElasticNet": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_q_en.get_coefficients().items()
            ],
            "pooledRaceRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_r_ri.get_coefficients().items()
            ],
            "pooledRacePostQualiRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_rpq_ri.get_coefficients().items()
            ],
            "pooledEffectiveByCircuit": pooled_eff_by_circuit,
        },
    }

    out_path = PATHS.root / "web" / "src" / "data" / "f1Data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"4/4 Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    export_all()
