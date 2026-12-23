"""Command line: python -m neuroforge --help."""
import argparse
import json
import sys
from pathlib import Path
from .core import ExperimentError, audit_events, compile_plan, run, validate_cohort


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit and analyze aligned brain-encoding predictions.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="Validate metadata and events and compile a content-addressed plan")
    p.add_argument("manifest", type=Path)
    p = sub.add_parser("run", help="Create atomic contrast and provenance bundle")
    p.add_argument("manifest", type=Path); p.add_argument("output", type=Path)
    p = sub.add_parser("audit", help="Check timing and duplicate word events in an event CSV")
    p.add_argument("events", type=Path); p.add_argument("--duration", required=True)
    p = sub.add_parser("validate", help="Compare predictions to aligned empirical cohort mean")
    p.add_argument("prediction", type=Path); p.add_argument("observed", type=Path, nargs="+")
    p = sub.add_parser("export", help="Convert actual NPY model predictions into ROI CSV (requires NumPy)")
    p.add_argument("predictions", type=Path); p.add_argument("times", type=Path)
    p.add_argument("regions", type=Path); p.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_events(args.events, args.duration)
        elif args.command == "plan":
            plan = compile_plan(args.manifest)
            result = {"plan_id": plan.plan_id, "unique_prediction_sources": len(plan.sources), "provenance": plan.provenance}
        elif args.command == "run":
            result = run(args.manifest, args.output)
        elif args.command == "validate":
            result = validate_cohort(args.prediction, args.observed)
        else:
            from .tribe import export_npy
            result = export_npy(args.predictions, args.times, args.regions, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if args.command == "audit" and not result["valid"] else 0
    except (ExperimentError, OSError, ValueError, OverflowError, ImportError) as exc:
        print(f"neuroforge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
