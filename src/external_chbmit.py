"""Prepare fixed, patient-disjoint-ready CHB-MIT scalp EEG excerpts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly

from src.external_edf import EDFHeader, read_excerpt, read_header


BASE_URL = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/"
DATASET_URL = "https://physionet.org/content/chbmit/1.0.0/"
INDEX = "RECORDS-WITH-SEIZURES"
CASES = tuple(f"chb{case:02d}" for case in range(1, 25) if case != 21)
CHANNELS = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
)
ELECTRODE_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
SOURCE_HZ = 256
TARGET_HZ = 128
WINDOW_SECONDS = 4
EXCERPT_SECONDS = 1200


@dataclass(frozen=True)
class Excerpt:
    patient: str
    recording: str
    header: EDFHeader
    start: int
    duration: int
    original_events: tuple[tuple[int, int], ...]
    events: tuple[tuple[int, int], ...]
    channel_indices: tuple[int, ...]
    channel_signs: tuple[int, ...]

    @property
    def source_path(self) -> str:
        return f"{self.patient}/{self.recording}"


def download_metadata(source_path: str, cache: Path) -> bytes:
    destination = cache / source_path
    if not destination.exists():
        with urlopen(BASE_URL + source_path, timeout=60) as response:
            content = response.read()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(destination)
    return destination.read_bytes()


def parse_summary(summary: str) -> dict[str, tuple[tuple[int, int], ...]]:
    """Read both numbered and unnumbered annotations in official case summaries."""
    files = {}
    for record in re.split(r"^File Name:\s*", summary, flags=re.MULTILINE)[1:]:
        name = record.splitlines()[0].strip()
        count = re.search(r"^Number of Seizures in File:\s*(\d+)", record, re.MULTILINE)
        times = re.findall(
            r"^Seizure(?:\s+\d+)?\s+(Start|End) Time:\s*(\d+)\s+seconds",
            record,
            re.MULTILINE,
        )
        if count is None or len(times) != 2 * int(count[1]) or name in files:
            raise ValueError(f"Invalid or duplicate seizure summary entry for {name}")
        events = []
        for (first, onset), (last, offset) in zip(times[::2], times[1::2]):
            if (first, last) != ("Start", "End") or int(onset) >= int(offset):
                raise ValueError(f"Invalid seizure interval for {name}")
            events.append((int(onset), int(offset)))
        files[name] = tuple(sorted(events))
    if not files:
        raise ValueError("No recording entries in CHB-MIT summary")
    return files


def select_channels(header: EDFHeader) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Resolve aliases, with the first direct match winning over reversed polarity."""
    by_label = {}
    for index, (label, hz) in enumerate(zip(header.channels, header.sampling_hz)):
        if hz != SOURCE_HZ:
            continue
        parts = label.upper().strip().removeprefix("EEG ").split("-")
        name = "-".join(ELECTRODE_ALIASES.get(part.strip(), part.strip()) for part in parts)
        by_label.setdefault(name, index)
    indices = []
    signs = []
    for channel in CHANNELS:
        reverse = "-".join(reversed(channel.split("-")))
        if channel in by_label:
            indices.append(by_label[channel])
            signs.append(1)
        elif reverse in by_label:
            indices.append(by_label[reverse])
            signs.append(-1)
        else:
            return None
    return tuple(indices), tuple(signs)


def excerpt_span(onset: int, source_duration: float) -> tuple[int, int]:
    usable_duration = int(source_duration) // WINDOW_SECONDS * WINDOW_SECONDS
    duration = min(EXCERPT_SECONDS, usable_duration)
    centered_start = (onset - EXCERPT_SECONDS // 2) // WINDOW_SECONDS * WINDOW_SECONDS
    return max(0, min(centered_start, usable_duration - duration)), duration


def window_labels(starts: np.ndarray, events: tuple[tuple[int, int], ...]) -> np.ndarray:
    midpoints = starts + WINDOW_SECONDS // 2
    labels = np.zeros(len(starts), dtype=bool)
    for onset, offset in events:
        labels |= (onset <= midpoints) & (midpoints < offset)
    return labels.astype(np.uint8)


def select_excerpt(
    patient: str,
    index: set[str],
    annotations: dict[str, tuple[tuple[int, int], ...]],
    cache: Path,
) -> tuple[Excerpt | None, dict[str, str]]:
    rejected = {}
    for recording, events in sorted(annotations.items()):
        relative_path = f"{patient}/{recording}"
        if not events or relative_path not in index:
            continue
        header = read_header(BASE_URL, relative_path, cache)
        channel_map = select_channels(header)
        if channel_map is None:
            rejected[recording] = "Missing 256 Hz channels required for the common montage"
            continue
        if any(offset > header.duration for _, offset in events):
            rejected[recording] = "An annotated interval extends beyond the EDF duration"
            continue
        start, duration = excerpt_span(events[0][0], header.duration)
        end = start + duration
        clipped = tuple((max(onset, start), min(offset, end)) for onset, offset in events
                        if start < offset and onset < end)
        labels = window_labels(np.arange(start, end, WINDOW_SECONDS), clipped)
        if not np.any(labels == 1) or not np.any(labels == 0):
            rejected[recording] = "Excerpt has no seizure or no background window"
            continue
        indices, signs = channel_map
        return Excerpt(patient, recording, header, start, duration, events, clipped, indices, signs), rejected
    return None, rejected


def extract_windows(excerpt: Excerpt, cache: Path) -> tuple[np.ndarray, str]:
    data, data_sha256 = read_excerpt(
        BASE_URL, excerpt.source_path, cache, excerpt.header, excerpt.start, excerpt.duration,
        excerpt.channel_indices,
    )
    expected = (len(CHANNELS), SOURCE_HZ * excerpt.duration)
    if data.shape != expected or not np.isfinite(data).all():
        raise ValueError(f"Unexpected data shape or nonfinite samples in {excerpt.source_path}")
    data = data * np.asarray(excerpt.channel_signs, dtype=data.dtype)[:, None]
    samples = resample_poly(data, 1, SOURCE_HZ // TARGET_HZ, axis=-1, padtype="line")
    windows = samples.reshape(len(CHANNELS), -1, WINDOW_SECONDS * TARGET_HZ).transpose(1, 0, 2)
    return np.ascontiguousarray(windows, dtype=np.float32), data_sha256


def write_csv(path: Path, fields: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def prepare(cache: Path, data: Path, results: Path, workers: int, plan_only: bool) -> None:
    def summary_path(case: str) -> str:
        return f"{case}/{case}-summary.txt"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        metadata_paths = (INDEX, *(summary_path(case) for case in CASES))
        metadata = dict(zip(metadata_paths, pool.map(lambda path: download_metadata(path, cache), metadata_paths)))
        index = set(metadata[INDEX].decode("ascii").split())
        summaries = {case: parse_summary(metadata[summary_path(case)].decode("ascii")) for case in CASES}
        eligible_index = {path for path in index if path.split("/", 1)[0] in summaries}
        annotated = {f"{case}/{name}" for case, records in summaries.items() for name, events in records.items() if events}
        options = pool.map(lambda case: select_excerpt(case, index, summaries[case], cache), CASES)
        selected = []
        rejected = {}
        skipped = {"chb21": "PhysioNet identifies this case as a later visit by the chb01 participant"}
        for case, (excerpt, reasons) in zip(CASES, options):
            if reasons:
                rejected[case] = reasons
            if excerpt is None:
                skipped[case] = "No annotated EDF with a compatible, two-class excerpt"
            else:
                selected.append(excerpt)
                print(f"{case}: {excerpt.recording}, {excerpt.start}–{excerpt.start + excerpt.duration} s", flush=True)
        for case, reason in sorted(skipped.items()):
            print(f"Skipped {case}: {reason}", flush=True)
        if not selected:
            raise ValueError("No eligible CHB-MIT recording excerpts")
        if plan_only:
            return
        signals = []
        patients = []
        recordings = []
        starts = []
        labels = []
        manifest = []
        event_rows = []
        sources = []
        extracted = pool.map(lambda excerpt: extract_windows(excerpt, cache), selected)
        for excerpt, (windows, digest) in zip(selected, extracted):
            window_starts = np.arange(excerpt.start, excerpt.start + excerpt.duration, WINDOW_SECONDS, dtype=np.int32)
            window_targets = window_labels(window_starts, excerpt.events)
            if len(windows) != len(window_starts):
                raise ValueError(f"Window count mismatch in {excerpt.source_path}")
            signals.append(windows)
            patients.extend([excerpt.patient] * len(windows))
            recordings.extend([excerpt.recording] * len(windows))
            starts.append(window_starts)
            labels.append(window_targets)
            manifest.append((excerpt.patient, excerpt.recording, excerpt.start, excerpt.duration))
            event_rows.extend((excerpt.patient, excerpt.recording, onset, offset) for onset, offset in excerpt.events)
            sources.append({
                "path": excerpt.source_path,
                "edf_duration_seconds": excerpt.header.duration,
                "edf_header_sha256": excerpt.header.sha256,
                "edf_excerpt_records_sha256": digest,
                "source_channel_indices_zero_based": excerpt.channel_indices,
                "source_channel_labels": [excerpt.header.channels[i] for i in excerpt.channel_indices],
                "channel_polarities": excerpt.channel_signs,
                "source_seizure_intervals_seconds": excerpt.original_events,
                "positive_windows": int(window_targets.sum()),
                "total_windows": len(windows),
            })
            print(f"Extracted {excerpt.patient}: {len(windows)} windows ({window_targets.sum()} seizure)", flush=True)

    data.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    temporary_windows = data / "windows.part.npz"
    np.savez_compressed(
        temporary_windows,
        signals=np.concatenate(signals),
        patient=np.asarray(patients),
        recording=np.asarray(recordings),
        start=np.concatenate(starts),
        label=np.concatenate(labels),
    )
    temporary_windows.replace(data / "windows.npz")
    write_csv(results / "manifest.csv", ("patient", "recording", "start", "duration"), manifest)
    write_csv(results / "events.csv", ("patient", "recording", "onset", "offset"), event_rows)
    write_csv(results / "skips.csv", ("patient", "reason"), sorted(skipped.items()))
    provenance = {
        "dataset": DATASET_URL,
        "download_base": BASE_URL,
        "source_metadata_sha256": {path: hashlib.sha256(content).hexdigest() for path, content in metadata.items()},
        "candidate_cases": CASES,
        "candidate_selection": "First lexically sorted EDF listed as seizure-positive in both source texts with the common montage and both window classes",
        "case_24": "Later addition with no demographics in PhysioNet SUBJECT-INFO",
        "skipped_cases": skipped,
        "rejected_recordings_before_selection": rejected,
        "source_index_only": sorted(eligible_index - annotated),
        "source_summary_only": sorted(annotated - eligible_index),
        "channels": CHANNELS,
        "channel_selection": "First direct channel match, then reversed channel with sign inversion. T3/T4/T5/T6 are aliases for T7/T8/P7/P8.",
        "unit": "microvolt",
        "source_hz": SOURCE_HZ,
        "output_hz": TARGET_HZ,
        "resampling": "Continuous excerpt, scipy.signal.resample_poly, default Kaiser anti-alias filter and line padding",
        "window_seconds": WINDOW_SECONDS,
        "target_excerpt_seconds": EXCERPT_SECONDS,
        "excerpt_start": "First annotated onset minus 600 seconds, floor to 4 seconds, clamp to fit full windows in the EDF",
        "window_target": "1 if the midpoint is inside any annotated interval [onset, offset), else 0",
        "event_coordinates": "Seconds from original EDF start, clipped to the retained excerpt",
        "patient_count": len(selected),
        "recording_count": len(manifest),
        "event_count": len(event_rows),
        "window_count": len(patients),
        "positive_windows": sum(int(targets.sum()) for targets in labels),
        "recordings": sources,
    }
    (results / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/external/chbmit"))
    parser.add_argument("--results", type=Path, default=Path("results/external/chbmit"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true", help="Check annotations and EDF headers without fetching signal data.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    prepare(args.data / "source", args.data, args.results, args.workers, args.plan_only)


if __name__ == "__main__":
    main()
