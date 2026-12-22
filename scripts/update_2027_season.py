"""Automated blind out-of-sample forecast runner for the frozen 2027 F1 season.

Wraps the existing ingestion and export scripts via ``subprocess.run`` without
duplicating data processing or model math, preserves historical 2022-2026 data,
and writes an immutable UTC-timestamped JSON forecast manifest after export.

Usage:
    python scripts/update_2027_season.py --dry-run
    python scripts/update_2027_season.py --year 2027 --mode testing
    python scripts/update_2027_season.py --year 2027 --mode weekend
    python scripts/update_2027_season.py --year 2027 --mode full
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_DIR = Path("artifacts/forecasts_2027")
DEFAULT_F1_DATA_PATH = ROOT / "web" / "src" / "data" / "f1Data.json"
DEFAULT_DRIVER_STARTS_PATH = ROOT / "data" / "reference" / "driver_career_starts_pre_2022.json"
FROZEN_TAG = "v1.0-pre-2027"
PROTECTED_HISTORICAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)

TESTING_SCRIPT = ROOT / "scripts" / "build_preseason_testing.py"
WEEKEND_SCRIPT = ROOT / "scripts" / "build_full_openf1_dataset.py"
EXPORT_SCRIPT = ROOT / "scripts" / "export_web_data.py"


@dataclass(frozen=True)
class PipelineStep:
    """Single subprocess invocation within the update pipeline."""

    name: str
    script_path: Path
    argv: tuple[str, ...]
    description: str
    outputs: tuple[Path, ...]


def compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_testing_manifest_has_year(
    year: int,
    *,
    testing_script: Path = TESTING_SCRIPT,
) -> bool:
    """Statically inspect ``OPENF1_TEST_MANIFEST`` in ``build_preseason_testing.py`` without imports or I/O side effects."""
    if not testing_script.exists():
        return False
    tree = ast.parse(testing_script.read_text(encoding="utf-8"), filename=str(testing_script))
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name == "OPENF1_TEST_MANIFEST" and isinstance(value_node, ast.Dict):
            for key in value_node.keys:
                if isinstance(key, ast.Constant) and key.value == int(year):
                    return True
    return False


def build_pipeline_steps(
    year: int,
    mode: str,
    *,
    skip_export: bool = False,
    python_executable: str | None = None,
    root: Path = ROOT,
) -> list[PipelineStep]:
    """Build the ordered subprocess pipeline steps for ``mode`` while preserving 2022-2026 history."""
    yr = int(year)
    if yr < 2023:
        raise ValueError(f"--year must be >= 2023 (got {yr}).")
    if mode not in ("testing", "weekend", "full"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'testing', 'weekend', or 'full'.")

    py = python_executable or sys.executable
    openf1_years = sorted(set(range(2023, max(2026, yr) + 1)) | {yr})
    testing_years = [2022] + openf1_years

    testing_script = root / "scripts" / "build_preseason_testing.py"
    weekend_script = root / "scripts" / "build_full_openf1_dataset.py"
    export_script = root / "scripts" / "export_web_data.py"

    steps: list[PipelineStep] = []
    if mode in ("testing", "full"):
        # Pass full 2022..year range because build_preseason_testing.py rewrites preseason_testing_features.parquet
        # from args.years; prior-year raw caches under data/cache and data/openf1_cache remain untouched.
        steps.append(
            PipelineStep(
                name="fetch_preseason_testing",
                script_path=testing_script,
                argv=(py, str(testing_script), "--years", *[str(y) for y in testing_years]),
                description=(
                    f"Rebuild Bahrain pre-season testing parquet for {testing_years[0]}-{testing_years[-1]} "
                    "(reuses cached 2022-2026 raw files; fetches new year when in OPENF1_TEST_MANIFEST)"
                ),
                outputs=(root / "data" / "processed" / "preseason_testing_features.parquet",),
            )
        )

    if mode in ("weekend", "full"):
        # Pass full 2023..year range because build_full_openf1_dataset.py rewrites f1_openf1_2023_2026.parquet
        # from args.years; merge_and_save_weekend_dataset retains 2022 FastF1 rows automatically.
        steps.append(
            PipelineStep(
                name="fetch_openf1_weekends",
                script_path=weekend_script,
                argv=(py, str(weekend_script), "--years", *[str(y) for y in openf1_years]),
                description=(
                    f"Rebuild OpenF1 Grand Prix dataset for {openf1_years[0]}-{openf1_years[-1]} and merge 2022 FastF1 "
                    "(reuses cached 2022-2026 raw files; never deletes prior-year caches)"
                ),
                outputs=(
                    root / "data" / "processed" / "f1_openf1_2023_2026.parquet",
                    root / "data" / "processed" / "f1_weekend_dataset.parquet",
                ),
            )
        )

    if not skip_export:
        steps.append(
            PipelineStep(
                name="export_web_data",
                script_path=export_script,
                argv=(py, str(export_script)),
                description="Run frozen causal backtests & championship simulations and write web/src/data/f1Data.json",
                outputs=(root / "web" / "src" / "data" / "f1Data.json",),
            )
        )

    return steps


def _compact_standing_rows(rows: Sequence[dict[str, Any]], *, id_key: str, limit: int | None) -> list[dict[str, Any]]:
    keep_fields = (
        id_key,
        "team",
        "lineageId",
        "ytdPoints",
        "expectedFinalPoints",
        "pointsP25",
        "pointsP50",
        "pointsP75",
        "pChampion",
        "pTop3",
        "expectedFinalRank",
    )
    selected = rows[:limit] if limit is not None else rows
    compact: list[dict[str, Any]] = []
    for row in selected:
        item = {k: row[k] for k in keep_fields if k in row}
        compact.append(item)
    return compact


def _summarize_checkpoint(cp: dict[str, Any] | None, *, source: str) -> dict[str, Any] | None:
    if cp is None:
        return None
    wdc_rows = cp.get("wdc") or []
    wcc_rows = cp.get("wcc") or []
    return {
        "round": cp.get("round"),
        "after_event": cp.get("afterEvent"),
        "source": source,
        "wdc_top10": _compact_standing_rows(wdc_rows, id_key="driver", limit=10),
        "wcc_all": _compact_standing_rows(wcc_rows, id_key="lineageId", limit=None),
    }


def _find_round_checkpoint(checkpoints: Sequence[dict[str, Any]], target_round: int) -> dict[str, Any] | None:
    for cp in checkpoints:
        if cp.get("round") == target_round:
            return cp
    return None


def extract_forecast_summary(f1_data: dict[str, Any], year: int) -> dict[str, Any]:
    """Extract compact ``R0``, ``R0+``, and latest-round championship forecast summaries for ``year``."""
    championship = f1_data.get("championship") or {}
    seasons = championship.get("seasons") or {}
    available_years = sorted(str(y) for y in seasons.keys())
    yr_key = str(int(year))

    if yr_key not in seasons:
        return {
            "year": int(year),
            "present": False,
            "available_years": available_years,
            "total_rounds": None,
            "sprint_rounds": [],
            "r0_pre_testing": None,
            "r0_post_testing": None,
            "latest_round": None,
        }

    season = seasons[yr_key] or {}
    pre_cps = list(season.get("checkpoints") or [])
    post_cps = list(season.get("postTestingCheckpoints") or [])

    r0_pre = _summarize_checkpoint(_find_round_checkpoint(pre_cps, 0), source="pre_testing")
    r0_post = _summarize_checkpoint(_find_round_checkpoint(post_cps, 0), source="post_testing")

    latest_source = "post_testing" if post_cps else "pre_testing"
    latest_pool = post_cps if post_cps else pre_cps
    latest_cp = max(latest_pool, key=lambda c: int(c.get("round", -1))) if latest_pool else None

    return {
        "year": int(year),
        "present": True,
        "available_years": available_years,
        "total_rounds": season.get("totalRounds"),
        "sprint_rounds": list(season.get("sprintRounds") or []),
        "r0_pre_testing": r0_pre,
        "r0_post_testing": r0_post,
        "latest_round": _summarize_checkpoint(latest_cp, source=latest_source),
    }


def read_git_state(root: Path = ROOT) -> tuple[str, bool]:
    """Return ``(git_sha, git_dirty)`` for ``root`` without modifying repo state."""
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            check=True,
            capture_output=True,
            text=True,
        )
        sha = sha_proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown", False

    try:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            check=True,
            capture_output=True,
            text=True,
        )
        dirty = bool(status_proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = False
    return sha, dirty


def build_snapshot_manifest(
    *,
    year: int,
    mode: str,
    f1_data_path: Path = DEFAULT_F1_DATA_PATH,
    driver_starts_path: Path | None = DEFAULT_DRIVER_STARTS_PATH,
    commands_executed: Sequence[Sequence[str]] | None = None,
    git_sha: str | None = None,
    git_dirty: bool | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build an immutable forecast manifest dictionary from an exported ``f1Data.json``."""
    ts = now_utc or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)

    f1_data = json.loads(f1_data_path.read_text(encoding="utf-8"))
    f1_sha = compute_sha256(f1_data_path)

    drv_sha: str | None = None
    if driver_starts_path is not None and driver_starts_path.exists():
        drv_sha = compute_sha256(driver_starts_path)

    if git_sha is None or git_dirty is None:
        detected_sha, detected_dirty = read_git_state()
        git_sha = detected_sha if git_sha is None else git_sha
        git_dirty = detected_dirty if git_dirty is None else git_dirty

    try:
        rel_f1 = str(f1_data_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        rel_f1 = str(f1_data_path).replace("\\", "/")

    return {
        "schema_version": "1.0",
        "generated_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "year": int(year),
        "mode": str(mode),
        "frozen_tag": FROZEN_TAG,
        "git_sha": str(git_sha),
        "git_dirty": bool(git_dirty),
        "f1_data_path": rel_f1,
        "f1_data_sha256": f1_sha,
        "driver_starts_sha256": drv_sha,
        "protected_historical_years": list(PROTECTED_HISTORICAL_YEARS),
        "commands_executed": [list(cmd) for cmd in (commands_executed or ())],
        "forecast_summary": extract_forecast_summary(f1_data, year),
    }


def format_snapshot_filename(year: int, mode: str, now_utc: datetime | None = None) -> str:
    """Return canonical immutable snapshot filename ``<year>_<mode>_<UTC_YYYYMMDDTHHMMSSZ>.json``."""
    ts = now_utc or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    stamp = ts.strftime("%Y%m%dT%H%M%SZ")
    return f"{int(year)}_{mode}_{stamp}.json"


def write_snapshot_manifest(
    manifest: dict[str, Any],
    snapshot_dir: Path,
    *,
    year: int,
    mode: str,
    now_utc: datetime | None = None,
) -> Path:
    """Write ``manifest`` exclusively (``'x'`` mode) so prior forecast snapshots are never overwritten."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ts = now_utc
    if ts is None and manifest.get("generated_at_utc"):
        ts = datetime.strptime(str(manifest["generated_at_utc"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    out_path = snapshot_dir / format_snapshot_filename(year, mode, now_utc=ts)
    payload = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    with out_path.open("x", encoding="utf-8") as fh:
        fh.write(payload)
    return out_path


def _resolve_snapshot_dir(raw: Path) -> Path:
    return raw if raw.is_absolute() else (ROOT / raw)


def _print_dry_run(
    *,
    year: int,
    mode: str,
    skip_export: bool,
    snapshot_dir: Path,
    steps: Sequence[PipelineStep],
) -> None:
    manifest_has_yr = check_testing_manifest_has_year(year) if mode in ("testing", "full") else None
    target_pattern = snapshot_dir / f"{int(year)}_{mode}_<UTC_YYYYMMDDTHHMMSSZ>.json"

    print(f"=== DRY RUN: Blind Out-of-Sample Update (year={year}, mode={mode}, skip_export={skip_export}) ===")
    print(f"Frozen tag: {FROZEN_TAG}")
    print(f"Protected historical years (never deleted/overwritten raw caches): {list(PROTECTED_HISTORICAL_YEARS)}")
    print(f"Preserved raw cache dirs: {ROOT / 'data' / 'cache'}, {ROOT / 'data' / 'openf1_cache'}")
    print(f"Frozen reference file: {DEFAULT_DRIVER_STARTS_PATH}")
    print(f"Target web export: {DEFAULT_F1_DATA_PATH}")
    if skip_export:
        print("Snapshot manifest: skipped (--skip-export)")
    else:
        print(f"Snapshot manifest target: {target_pattern}")
    if manifest_has_yr is False:
        print(
            f"NOTE: OPENF1_TEST_MANIFEST in {TESTING_SCRIPT.name} does not yet include {year}; "
            "add testing session_key entries before live pre-season testing ingestion."
        )
    elif manifest_has_yr is True:
        print(f"Testing manifest check: OPENF1_TEST_MANIFEST contains {year}.")

    print("\nOrdered pipeline steps:")
    for idx, step in enumerate(steps, start=1):
        exists_str = "ok" if step.script_path.exists() else "MISSING"
        print(f"  {idx}. [{step.name}] ({exists_str})")
        print(f"     desc: {step.description}")
        print(f"     cmd : {' '.join(step.argv)}")
        for out_p in step.outputs:
            print(f"     out : {out_p}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen f1-predictor pipeline for a blind out-of-sample season and write a pre-race snapshot."
    )
    parser.add_argument("--year", type=int, default=2027, help="Target season year (default: 2027)")
    parser.add_argument(
        "--mode",
        choices=("testing", "weekend", "full"),
        default="full",
        help="Pipeline slice to run: testing | weekend | full (default: full)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print ordered steps, paths, and snapshot target without network calls or writes",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip export_web_data.py and forecast manifest snapshot writing",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="Directory for immutable timestamped forecast manifests (default: artifacts/forecasts_2027)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.year < 2023:
        print(f"ERROR: --year must be >= 2023 (got {args.year}).", file=sys.stderr)
        return 2

    snapshot_dir = _resolve_snapshot_dir(args.snapshot_dir)
    steps = build_pipeline_steps(args.year, args.mode, skip_export=args.skip_export)

    if args.dry_run:
        _print_dry_run(
            year=args.year,
            mode=args.mode,
            skip_export=args.skip_export,
            snapshot_dir=snapshot_dir,
            steps=steps,
        )
        return 0

    for step in steps:
        if not step.script_path.exists():
            raise FileNotFoundError(f"Required pipeline script not found: {step.script_path}")

    executed: list[tuple[str, ...]] = []
    for step in steps:
        print(f"==> [{step.name}] {' '.join(step.argv)}")
        subprocess.run(list(step.argv), cwd=str(ROOT), check=True)
        executed.append(step.argv)

    if not args.skip_export:
        now_utc = datetime.now(timezone.utc)
        manifest = build_snapshot_manifest(
            year=args.year,
            mode=args.mode,
            f1_data_path=DEFAULT_F1_DATA_PATH,
            driver_starts_path=DEFAULT_DRIVER_STARTS_PATH,
            commands_executed=executed,
            now_utc=now_utc,
        )
        out_path = write_snapshot_manifest(
            manifest,
            snapshot_dir,
            year=args.year,
            mode=args.mode,
            now_utc=now_utc,
        )
        print(f"==> Immutable forecast snapshot written: {out_path}")
        if not manifest["forecast_summary"]["present"]:
            print(
                f"NOTE: {args.year} is not yet present in {DEFAULT_F1_DATA_PATH.name} "
                f"(available_years={manifest['forecast_summary']['available_years']})."
            )
    else:
        print("==> Export skipped (--skip-export); no forecast snapshot manifest written.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
