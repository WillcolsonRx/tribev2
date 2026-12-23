"""Repeatable CPU benchmark: fused contrast pass vs one full pass per contrast.

Synthetic CSV analysis only. This does not benchmark neural inference.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import replace
import json
import platform
from pathlib import Path
import statistics
import tempfile
import time
import tracemalloc
from .core import compile_plan, stream


def consume(plan, repeated=False):
    totals = {name: 0.0 for name in plan.contrasts}
    plans = [replace(plan, contrasts={name: terms}) for name, terms in plan.contrasts.items()] if repeated else [plan]
    for current in plans:
        for _, _, results in stream(current):
            for name, values in results.items():
                totals[name] += sum(values)
    return totals


def benchmark(rows=1000, conditions=6, contrasts=12, rois=8, trials=3):
    if min(rows, rois, trials, contrasts) < 1 or conditions < 2:
        raise ValueError("Positive dimensions and at least two conditions required")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); manifest = root / "experiment.json"
        doc = {"version": 1, "model":"synthetic benchmark", "space":"synthetic", "units":"arbitrary", "time_reference":"seconds", "conditions": {}, "contrasts": {}}
        for i in range(conditions):
            name = f"c{i}"; path = root / f"{name}.csv"
            with path.open("w", newline="") as h:
                writer = csv.writer(h); writer.writerow(["time", *[f"r{j}" for j in range(rois)]])
                for t in range(rows): writer.writerow([t, *[((i+1)*(t+1)*(j+1)%103)/11 for j in range(rois)]])
            doc["conditions"][name] = {"predictions": path.name}
        for i in range(contrasts):
            a = i % conditions; b = (a + 1 + i // conditions) % conditions
            if a == b: b = (b+1) % conditions
            doc["contrasts"][f"k{i}"] = {f"c{a}":1, f"c{b}":-1}
        manifest.write_text(json.dumps(doc))
        plan = compile_plan(manifest)
        expected = consume(plan, True)
        assert consume(plan) == expected, "Different output values"
        times = {"fused": [], "repeated": []}; memory = {}
        for trial in range(trials):
            modes = [("fused", False), ("repeated", True)]
            if trial % 2: modes.reverse()
            for name, repeated in modes:
                t0 = time.perf_counter(); actual = consume(plan, repeated); elapsed = time.perf_counter() - t0
                assert actual == expected; times[name].append(elapsed)
        for name, repeated in [("fused",False),("repeated",True)]:
            tracemalloc.start(); actual = consume(plan, repeated); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            assert actual == expected; memory[name] = peak
        medians = {k: statistics.median(v) for k,v in times.items()}
        return {"workload":{"rows_per_condition":rows,"conditions":conditions,"contrasts":contrasts,"rois":rois,"trials":trials},
                "environment":{"python":platform.python_version(),"platform":platform.platform()},
                "verified_equal_checksums":True,"median_seconds":medians,"individual_seconds":times,
                "peak_traced_python_bytes":memory,"speedup_repeated_over_fused":medians["repeated"]/medians["fused"],
                "csv_data_passes":{"fused":conditions,"repeated":conditions*contrasts},
                "scope":"In-memory consumption of streaming contrast results, includes per-pass source rehash; excludes plan compilation, disk output, model inference. Python allocation peak is not process RSS."}

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,default=1000);parser.add_argument("--conditions",type=int,default=6)
    parser.add_argument("--contrasts",type=int,default=12);parser.add_argument("--rois",type=int,default=8);parser.add_argument("--trials",type=int,default=3)
    args=parser.parse_args();print(json.dumps(benchmark(**vars(args)),indent=2))
