"""Strict, streaming experiment compiler. Python standard library only."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from collections.abc import Iterator
from itertools import zip_longest

from . import __version__


class ExperimentError(ValueError):
    """An experiment cannot be analyzed safely."""


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


def _name(value: object, what: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ExperimentError(f"Invalid {what}: {value!r}")
    return value


def _number(value: object, what: str) -> float:
    if isinstance(value, bool):
        raise ExperimentError(f"Invalid {what}: boolean")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ExperimentError(f"Invalid {what}: {value!r}") from exc
    if not math.isfinite(result):
        raise ExperimentError(f"Non-finite {what}: {value!r}")
    return result


def _time(value: object, what: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ExperimentError(f"Invalid {what}: {value!r}") from exc
    if not result.is_finite():
        raise ExperimentError(f"Non-finite {what}")
    return result


def sha_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ExperimentError(f"Duplicate JSON key {key!r}")
            result[key] = value
        return result
    def invalid(value):
        raise ExperimentError(f"Invalid JSON constant {value}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=unique, parse_constant=invalid)


def _dict(value, what):
    if not isinstance(value, dict):
        raise ExperimentError(f"{what} must be an object")
    return value


def _fields(value, required, optional, what):
    obj = _dict(value, what)
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    if missing or extra:
        raise ExperimentError(f"{what}: missing={sorted(missing)}, unknown={sorted(extra)}")
    return obj


def _local(root: Path, value: object) -> Path:
    if not isinstance(value, str) or Path(value).is_absolute():
        raise ExperimentError("Input path must be relative to manifest")
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ExperimentError(f"Input missing or outside manifest directory: {value}")
    return path


@dataclass(frozen=True)
class Source:
    path: Path
    digest: str


@dataclass(frozen=True)
class Plan:
    metadata: dict
    sources: tuple[Source, ...]
    conditions: dict[str, int]
    source_hashes: tuple[tuple[Path, str], ...]
    contrasts: dict[str, tuple[tuple[int, float], ...]]
    provenance: dict
    plan_id: str


def audit_events(path: Path, duration: str | float) -> dict:
    """Audit event CSV (not full BIDS validation); overlapping modalities are legal."""
    duration = _time(duration, "stimulus duration")
    if duration <= 0:
        raise ExperimentError("Stimulus duration must be positive")
    findings, words, counts = [], set(), {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"type", "start", "duration"}
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not required <= set(reader.fieldnames):
            raise ExperimentError("Events CSV requires unique type,start,duration columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                findings.append({"row": line, "code": "malformed_row"}); continue
            kind = row["type"].strip()
            counts[kind] = counts.get(kind, 0) + 1
            try:
                start = _time(row["start"], "event start")
                length = _time(row["duration"], "event duration")
                if not kind or start < 0 or length < 0 or start + length > duration:
                    findings.append({"row": line, "code": "out_of_bounds"})
                if kind.lower() == "word":
                    # Identical transcript words at the identical time and timeline are suspicious.
                    key = (row.get("subject", ""), row.get("timeline", ""), start, length, row.get("text", ""))
                    if key in words:
                        findings.append({"row": line, "code": "duplicate_word"})
                    words.add(key)
            except ExperimentError:
                findings.append({"row": line, "code": "invalid_time"})
    if not counts:
        findings.append({"row": 1, "code": "empty_events"})
    return {"valid": not findings, "counts": counts, "findings": findings, "duration": str(duration)}


def compile_plan(manifest: Path) -> Plan:
    """Validate inputs and compile contrast weights, deduplicating identical sources."""
    manifest = manifest.resolve()
    root = manifest.parent
    raw = _fields(read_json(manifest), {"version", "model", "space", "units", "time_reference", "conditions", "contrasts"}, {"description"}, "manifest")
    if type(raw["version"]) is not int or raw["version"] != 1:
        raise ExperimentError("Expected manifest version 1")
    metadata = {key: raw[key] for key in ("model", "space", "units", "time_reference")}
    if any(not isinstance(v, str) or not v.strip() for v in metadata.values()):
        raise ExperimentError("space, units, time_reference must be nonempty strings")
    conditions_raw = _dict(raw["conditions"], "conditions")
    contrasts_raw = _dict(raw["contrasts"], "contrasts")
    if len(conditions_raw) < 2 or not contrasts_raw:
        raise ExperimentError("At least two conditions and one contrast required")
    sources, conditions, hashed_paths, source_indices, provenance_conditions = [], {}, {}, {}, {}
    for name, item in sorted(conditions_raw.items()):
        _name(name, "condition")
        item = _fields(item, {"predictions"}, {"events", "duration"}, f"condition {name}")
        path = _local(root, item["predictions"])
        if path not in hashed_paths:
            hashed_paths[path] = sha_file(path)
        digest = hashed_paths[path]
        if digest not in source_indices:
            source_indices[digest] = len(sources)
            sources.append(Source(path, digest))
        conditions[name] = source_indices[digest]
        entry = {"prediction_sha256": digest}
        if "events" in item or "duration" in item:
            if not {"events", "duration"} <= item.keys():
                raise ExperimentError(f"{name}: events and duration must be declared together")
            event_path = _local(root, item["events"])
            before = sha_file(event_path)
            audit = audit_events(event_path, item["duration"])
            if before != sha_file(event_path):
                raise ExperimentError(f"{name}: events changed during audit")
            if not audit["valid"]:
                raise ExperimentError(f"{name}: events audit failed: {audit['findings'][:8]}")
            entry.update(event_sha256=before, event_audit=audit)
        provenance_conditions[name] = entry
    contrasts, provenance_contrasts = {}, {}
    for name, weights in sorted(contrasts_raw.items()):
        _name(name, "contrast")
        weights = _dict(weights, f"contrast {name}")
        if not weights or set(weights) - conditions.keys():
            raise ExperimentError(f"{name}: unknown or empty conditions")
        weights = {k: _number(v, f"weight {k}") for k, v in sorted(weights.items())}
        if len([v for v in weights.values() if v != 0]) < 2 or abs(math.fsum(weights.values())) > 1e-12:
            raise ExperimentError(f"{name}: at least two nonzero weights summing to zero required")
        merged = {}
        for k, w in weights.items():
            index = conditions[k]
            merged.setdefault(index, []).append(w)
        contrasts[name] = tuple((i, math.fsum(ws)) for i, ws in sorted(merged.items()) if math.fsum(ws) != 0)
        provenance_contrasts[name] = weights
    provenance = {"engine_version": __version__, "schema_version": 1, "metadata": metadata,
                  "conditions": provenance_conditions, "contrasts": provenance_contrasts}
    return Plan(metadata, tuple(sources), conditions, tuple(hashed_paths.items()), contrasts, provenance, _digest(provenance))


def _header(reader, path):
    try:
        header = next(reader)
    except StopIteration as exc:
        raise ExperimentError(f"Empty prediction file: {path.name}") from exc
    if len(header) < 2 or header[0] != "time" or len(header) != len(set(header)):
        raise ExperimentError(f"{path.name}: unique `time,ROI...` columns required")
    for name in header[1:]:
        _name(name, "ROI")
    return tuple(header[1:])


def _rows(reader, n, path):
    previous = None
    for line, row in enumerate(reader, 2):
        if len(row) != n + 1:
            raise ExperimentError(f"{path.name}:{line}: invalid row length")
        time = _time(row[0], "prediction time")
        if previous is not None and time <= previous:
            raise ExperimentError(f"{path.name}:{line}: timestamps must strictly increase")
        previous = time
        values = tuple(_number(v, f"{path.name}:{line} prediction") for v in row[1:])
        yield time, values


def stream(plan: Plan) -> Iterator[tuple[tuple[str, ...], Decimal, dict[str, tuple[float, ...]]]]:
    """One aligned CSV pass per unique input; memory independent of number of rows."""
    with ExitStack() as stack:
        readers = [csv.reader(stack.enter_context(s.path.open(newline="", encoding="utf-8"))) for s in plan.sources]
        headers = [_header(r, s.path) for r, s in zip(readers, plan.sources)]
        rois = headers[0]
        if any(h != rois for h in headers):
            raise ExperimentError("ROI columns or order differ between predictions")
        sequences = [_rows(r, len(rois), s.path) for r, s in zip(readers, plan.sources)]
        count = 0
        for aligned in zip_longest(*sequences):
            if any(x is None for x in aligned):
                raise ExperimentError("Unequal prediction lengths; no silent truncation")
            time = aligned[0][0]
            if any(x[0] != time for x in aligned):
                raise ExperimentError(f"Unaligned timestamps at {time}; no implicit interpolation")
            values = [x[1] for x in aligned]
            outputs = {name: tuple(_number(math.fsum(w * values[i][j] for i, w in terms), "contrast") for j in range(len(rois))) for name, terms in plan.contrasts.items()}
            count += 1
            yield rois, time, outputs
        if not count:
            raise ExperimentError("No prediction rows")
    for path, digest in plan.source_hashes:
        if sha_file(path) != digest:
            raise ExperimentError(f"Input changed during analysis: {path.name}")


def run(manifest: Path, output: Path) -> dict:
    """Write a completed bundle atomically; invalid runs leave no result bundle."""
    plan = compile_plan(manifest)
    output = output.resolve()
    if output.exists():
        raise ExperimentError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".neuroforge-", dir=output.parent))
    try:
        n = 0
        stats = {}
        with (temp / "contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["contrast", "time", "roi", "value"])
            for rois, time, outputs in stream(plan):
                n += 1
                for name, values in outputs.items():
                    for roi, value in zip(rois, values):
                        writer.writerow([name, str(time), roi, format(value, ".17g")])
                        key = (name, roi)
                        mean, low, high = stats.get(key, (0.0, value, value))
                        stats[key] = (mean * ((n - 1) / n) + value / n, min(low, value), max(high, value))
        report = {"plan_id": plan.plan_id, "samples": n, "unique_prediction_sources": len(plan.sources),
                  "conditions": len(plan.conditions), "contrast_count": len(plan.contrasts),
                  "summary": [{"contrast": c, "roi": r, "mean": v[0], "min": v[1], "max": v[2]} for (c, r), v in sorted(stats.items())],
                  "provenance": plan.provenance,
                  "contrasts_sha256": sha_file(temp / "contrasts.csv"),
                  "interpretation": "Descriptive model prediction differences; not measured neural activity, causal or clinical evidence."}
        (temp / "report.json").write_bytes(canonical(report) + b"\n")
        # Do not overwrite a bundle created by another run between validation and publish.
        if output.exists():
            raise ExperimentError(f"Output already exists: {output}")
        os.rename(temp, output)
        return report
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def validate_cohort(prediction: Path, observed: list[Path]) -> dict:
    """Compare a cohort prediction with the time-aligned mean of supplied recordings.

    All input files must be independently preprocessed and use the same declared
    ROI definitions/units/timeline. This reports descriptive Pearson correlations,
    not inferential significance or validation of the preprocessing.
    """
    if len(observed) < 2 or len(set(p.resolve() for p in observed)) != len(observed):
        raise ExperimentError("Supply at least two distinct subject recording files")
    paths = [prediction, *observed]
    hashes = [sha_file(p) for p in paths]
    with ExitStack() as stack:
        readers = [csv.reader(stack.enter_context(p.open(newline="", encoding="utf-8"))) for p in paths]
        headers = [_header(reader, p) for reader, p in zip(readers, paths)]
        rois = headers[0]
        if any(h != rois for h in headers):
            raise ExperimentError("ROI columns or order differ between cohort files")
        sequences = [_rows(r, len(rois), p) for r, p in zip(readers, paths)]
        stats = [[0., 0., 0., 0., 0.] for _ in rois]
        n = 0
        for aligned in zip_longest(*sequences):
            if any(x is None for x in aligned):
                raise ExperimentError("Unequal cohort prediction lengths")
            t = aligned[0][0]
            if any(row[0] != t for row in aligned):
                raise ExperimentError(f"Unaligned cohort timestamps at {t}")
            n += 1
            for j, x in enumerate(aligned[0][1]):
                y = math.fsum(row[1][j] / len(observed) for row in aligned[1:])
                mx, my, sx, sy, cov = stats[j]
                dx, dy = x - mx, y - my
                mx += dx/n; my += dy/n
                stats[j] = [mx, my, sx + dx*(x-mx), sy + dy*(y-my), cov + dx*(y-my)]
        if n < 2:
            raise ExperimentError("At least two samples required for correlation")
    if hashes != [sha_file(p) for p in paths]:
        raise ExperimentError("Cohort input changed during evaluation")
    correlations = {}
    for roi, (_, _, sx, sy, cov) in zip(rois, stats):
        if not all(math.isfinite(v) for v in (sx,sy,cov)):
            raise ExperimentError(f"Non-finite covariance for {roi}")
        denom = math.sqrt(sx) * math.sqrt(sy) if sx > 0 and sy > 0 else 0
        correlations[roi] = max(-1., min(1., cov/denom)) if denom else None
    return {"subject_count":len(observed), "samples":n, "pearson_against_cohort_mean":correlations,
            "prediction_sha256":hashes[0], "observed_sha256":hashes[1:],
            "interpretation":"Descriptive ROI Pearson correlation with the mean of the supplied recordings; not a significance test or voxel-level replication."}
