"""CLI entry point to export the multi-track, multi-session Telemetry Theatre library."""

from __future__ import annotations

import argparse

from f1_predictor.telemetry import export_telemetry_library


def main() -> None:
    parser = argparse.ArgumentParser(description="Export multi-lap F1 telemetry JSON library")
    parser.add_argument("--skip-openf1", action="store_true", help="Export only locally cached FastF1 sessions")
    args = parser.parse_args()
    export_telemetry_library(include_openf1=not args.skip_openf1)


if __name__ == "__main__":
    main()
