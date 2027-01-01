"""Prepare fixed Siena excerpts for the cross-dataset scalp EEG benchmark."""

import csv
import hashlib
import math
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly

from src.external_edf import EDFHeader, read_excerpt, read_header


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external/siena"
RESULTS = ROOT / "results/external/siena"
EDF_SOURCE = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0"
NEMAR_COMMIT = "50f2fa7cd7eed24c3db13ffa5e515b22ace75c15"
ANNOTATION_SOURCE = f"https://raw.githubusercontent.com/nemarDatasets/nm000385/{NEMAR_COMMIT}"
FILE_MAP = "derivatives/szcore/szcore_file_map.tsv"
RAW_HZ = 512
TARGET_HZ = 128
WINDOW_SECONDS = 4
EXCERPT_SECONDS = 1200
PATIENT_COUNT = 14
MONTAGE = (
    ("FP1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
    ("FP2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),
)
ELECTRODE_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _annotation_bytes(relative_path: str) -> bytes:
    target = DATA / "szcore" / relative_path
    if target.exists():
        return target.read_bytes()
    with urlopen(f"{ANNOTATION_SOURCE}/{relative_path}", timeout=30) as response:
        contents = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as source_file:
        temporary = Path(source_file.name)
        try:
            source_file.write(contents)
            source_file.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return contents


def _tsv(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines(), delimiter="\t"))


def _montage_indices(header: EDFHeader) -> dict[str, int]:
    electrodes = {}
    required = {electrode for pair in MONTAGE for electrode in pair}
    for index, channel in enumerate(header.channels):
        electrode = channel.upper().removeprefix("EEG ").strip()
        electrode = ELECTRODE_ALIASES.get(electrode, electrode)
        if electrode in required:
            if electrode in electrodes:
                raise ValueError(f"Ambiguous electrode {electrode}")
            electrodes[electrode] = index
    missing = required.difference(electrodes)
    if missing:
        raise ValueError(f"Missing electrodes {', '.join(sorted(missing))}")
    if any(header.sampling_hz[index] != RAW_HZ for index in electrodes.values()):
        raise ValueError(f"Expected {RAW_HZ} Hz for all shared scalp channels")
    return electrodes


def _events(data: bytes, header_duration: float) -> tuple[list[tuple[float, float]], int]:
    valid = []
    invalid = 0
    for row in _tsv(data):
        if not row["eventType"].startswith("sz_"):
            continue
        onset = float(row["onset"])
        offset = onset + float(row["duration"])
        if 0 <= onset < offset <= header_duration:
            valid.append((onset, offset))
        else:
            invalid += 1
    return sorted(valid), invalid


def _extract_patient(
    task: tuple[str, list[dict[str, str]]],
) -> tuple[dict, list[dict], np.ndarray, np.ndarray, np.ndarray]:
    patient, records = task
    range_cache = DATA / "edf-ranges"
    rejected = []
    for row in sorted(records, key=lambda record: record["source_edf"]):
        relative_path = row["source_edf"]
        header = read_header(EDF_SOURCE, relative_path, range_cache)
        if (
            header.time.replace(":", ".") != row["edf_start_time"].replace(":", ".")
            or header.duration != float(row["duration_s"])
        ):
            raise ValueError(f"EDF disagrees with the annotation file map for {relative_path}")
        try:
            electrodes = _montage_indices(header)
        except ValueError as error:
            rejected.append(f"{relative_path}: {error}")
            continue
        annotation_path = row["nemar_events_file"]
        annotations = _annotation_bytes(annotation_path)
        original_events, invalid = _events(annotations, header.duration)
        if not original_events:
            rejected.append(f"{relative_path}: no valid SzCORE seizure")
            continue

        usable_seconds = math.floor(header.duration / WINDOW_SECONDS) * WINDOW_SECONDS
        duration = min(EXCERPT_SECONDS, usable_seconds)
        if not duration:
            rejected.append(f"{relative_path}: shorter than a single window")
            continue
        centered = math.floor((original_events[0][0] - EXCERPT_SECONDS / 2) / WINDOW_SECONDS) * WINDOW_SECONDS
        start = max(0, min(centered, usable_seconds - duration))
        end = start + duration
        recording = PurePosixPath(relative_path).name
        events = [
            dict(patient=patient, recording=recording, onset=max(start, onset), offset=min(end, offset))
            for onset, offset in original_events
            if onset < end and offset > start
        ]
        if not events:
            raise ValueError(f"No seizure intersects the selected excerpt for {relative_path}")

        selected = list(electrodes.values())
        signals, excerpt_sha256 = read_excerpt(EDF_SOURCE, relative_path, range_cache, header, start, duration, selected)
        selected_rows = {index: position for position, index in enumerate(selected)}
        bipolar = np.stack([
            signals[selected_rows[electrodes[left]]] - signals[selected_rows[electrodes[right]]]
            for left, right in MONTAGE
        ])
        sampled = resample_poly(bipolar, 1, RAW_HZ // TARGET_HZ, axis=-1, padtype="line")
        starts = np.arange(start, end, WINDOW_SECONDS, dtype=np.int32)
        windows = sampled.reshape(len(MONTAGE), len(starts), WINDOW_SECONDS * TARGET_HZ).transpose(1, 0, 2)
        windows = np.ascontiguousarray(windows, dtype=np.float32)
        if not np.isfinite(windows).all():
            raise ValueError(f"Nonfinite calibrated signal in {relative_path}")
        midpoints = starts + WINDOW_SECONDS / 2
        labels = np.zeros(len(starts), dtype=np.uint8)
        for event in events:
            labels |= (midpoints >= event["onset"]) & (midpoints < event["offset"])
        if not labels.any() or labels.all():
            rejected.append(f"{relative_path}: excerpt has no seizure or no background window")
            continue

        manifest = dict(
            patient=patient, recording=recording, start=start, duration=duration,
            edf_url=f"{EDF_SOURCE}/{relative_path}", edf_duration=header.duration,
            edf_header_sha256=header.sha256, edf_data_range_sha256=excerpt_sha256,
            source_channel_labels=" | ".join(f"{name}={header.channels[index]}" for name, index in electrodes.items()),
            annotation_url=f"{ANNOTATION_SOURCE}/{annotation_path}", szcore_release_path=row["szcore_file"],
            annotation_sha256=hashlib.sha256(annotations).hexdigest(), invalid_annotation_count=invalid,
            rejected_recordings=" | ".join(rejected), windows=len(starts),
            seizure_windows=int(labels.sum()), events=len(events),
        )
        print(
            f"{patient} {recording}, {start}–{end} s, {len(starts)} windows, {int(labels.sum())} seizure windows",
            flush=True,
        )
        return manifest, events, windows, starts, labels
    raise ValueError(f"No compatible annotated EDF for {patient}. {' | '.join(rejected)}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    grouped = defaultdict(list)
    for row in _tsv(_annotation_bytes(FILE_MAP)):
        patient = PurePosixPath(row["source_edf"]).parts[0]
        if int(row["n_seizures_szcore"]) > 0:
            grouped[patient].append(row)
    if len(grouped) != PATIENT_COUNT:
        raise ValueError(f"Expected {PATIENT_COUNT} Siena patients, found {len(grouped)}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        extracted = list(pool.map(_extract_patient, sorted(grouped.items())))
    manifests, event_groups, signals, starts, labels = zip(*extracted, strict=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as archive:
        temporary = Path(archive.name)
        try:
            window_counts = [len(grid) for grid in starts]
            np.savez_compressed(
                archive, signals=np.concatenate(signals), start=np.concatenate(starts), label=np.concatenate(labels),
                patient=np.repeat([row["patient"] for row in manifests], window_counts),
                recording=np.repeat([row["recording"] for row in manifests], window_counts),
            )
            archive.close()
            os.replace(temporary, DATA / "windows.npz")
        finally:
            temporary.unlink(missing_ok=True)
    _write_csv(RESULTS / "manifest.csv", list(manifests))
    _write_csv(RESULTS / "events.csv", [event for group in event_groups for event in group])


if __name__ == "__main__":
    main()
