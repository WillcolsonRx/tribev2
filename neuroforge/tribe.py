"""Optional NumPy bridge for genuine exported TRIBE v2 predictions.

Explicit timestamps are mandatory; no guesses about discarded segments or lag.
No model downloads, credentials or pickle loading are performed here.
"""
from __future__ import annotations
import csv
import os
import tempfile
from pathlib import Path
from .core import ExperimentError, _name, _time, read_json, sha_file


def export_npy(predictions: Path, times: Path, regions: Path, output: Path) -> dict:
    import numpy as np
    inputs = [predictions, times, regions]
    hashes = [sha_file(p) for p in inputs]
    arr = np.load(predictions, allow_pickle=False, mmap_mode="r")
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[0] == 0 or arr.dtype.kind not in "iuf":
        raise ExperimentError("Predictions must be a nonempty real numeric (time, vertex/voxel) NPY array")
    rois = read_json(regions)
    if not isinstance(rois, dict) or not rois:
        raise ExperimentError("Regions must map ROI names to nonempty index arrays")
    indices = []
    for name, ids in rois.items():
        _name(name, "ROI")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 or i >= arr.shape[1] for i in ids) or len(ids) != len(set(ids)):
            raise ExperimentError(f"Invalid or duplicate indices for ROI {name}")
        indices.append(ids)
    output = output.resolve()
    if output.exists():
        raise ExperimentError("Export destination already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=output.parent, prefix=".neuroforge-")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as out, times.open(newline="", encoding="utf-8") as t:
            writer, reader = csv.writer(out), csv.reader(t)
            if next(reader, None) != ["time"]:
                raise ExperimentError("Times CSV must have exactly one column named time")
            writer.writerow(["time", *rois.keys()])
            previous, count = None, 0
            for row in reader:
                if len(row) != 1 or count >= arr.shape[0]:
                    raise ExperimentError("Invalid timestamps or more timestamps than predictions")
                time = _time(row[0], "prediction timestamp")
                if previous is not None and time <= previous:
                    raise ExperimentError("Timestamps must strictly increase")
                previous = time
                if not np.isfinite(arr[count]).all():
                    raise ExperimentError(f"Non-finite predictions at row {count}")
                values = [float(np.mean(arr[count, ids], dtype=np.float64)) for ids in indices]
                if not np.isfinite(values).all():
                    raise ExperimentError(f"Non-finite ROI mean at row {count}")
                writer.writerow([str(time), *values]); count += 1
            if count != arr.shape[0]:
                raise ExperimentError("Fewer timestamps than predictions")
        if hashes != [sha_file(p) for p in inputs]:
            raise ExperimentError("Export input changed during conversion")
        # Atomic publication with a no-overwrite hard link on same filesystem.
        os.link(temp, output)
        return {"rows": count, "regions": list(rois), "prediction_sha256": hashes[0],
                "times_sha256": hashes[1], "region_indices_sha256": hashes[2], "output_sha256": sha_file(output)}
    finally:
        Path(temp).unlink(missing_ok=True)


def ablate_events(events, modality: str):
    """Return an event-level ablation, retaining upstream DataFrame dtypes.

    Audio removes the audio stream AND derived transcript events. Language
    removes transcript events only (spoken information remains acoustically).
    This is a model-input intervention, not an experimentally proven human effect.
    """
    groups = {"audio": {"Audio", "Word", "Text", "Sentence"},
              "language": {"Word", "Text", "Sentence"}, "video": {"Video", "Image"}}
    if modality not in groups or "type" not in events.columns:
        raise ExperimentError("Expected events with type and modality audio, language, or video")
    remove = events["type"].isin(groups[modality])
    if not remove.any():
        raise ExperimentError(f"No events found for {modality} ablation")
    result = events.loc[~remove].copy()
    if result.empty or not result["type"].isin({"Audio", "Video", "Image", "Word", "Text"}).any():
        raise ExperimentError("Ablation removed all usable stimuli")
    return result
