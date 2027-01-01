"""Read calibrated signal excerpts from public EDF files using HTTP byte ranges."""

import hashlib
import os
import re
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np


@dataclass(frozen=True)
class EDFHeader:
    channels: tuple[str, ...]
    units: tuple[str, ...]
    samples_per_record: tuple[int, ...]
    physical_min: tuple[str, ...]
    physical_max: tuple[str, ...]
    digital_min: tuple[str, ...]
    digital_max: tuple[str, ...]
    records: int
    record_duration: Fraction
    header_bytes: int
    date: str
    time: str
    sha256: str

    @property
    def duration(self) -> float:
        return float(self.records * self.record_duration)

    @property
    def record_bytes(self) -> int:
        return 2 * sum(self.samples_per_record)

    @property
    def sampling_hz(self) -> tuple[float, ...]:
        return tuple(float(n / self.record_duration) for n in self.samples_per_record)


def _read_range(url: str, cache_dir: Path, first: int, last: int) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    target = cache_dir / f"{key}-{first}-{last}.bin"
    length = last - first + 1
    if target.exists() and target.stat().st_size == length:
        return target.read_bytes()

    request = Request(url, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not re.fullmatch(rf"bytes {first}-{last}/\d+", content_range):
                    raise ValueError(f"Unexpected HTTP range for {url}: {response.status} {content_range}")
                data = response.read(length + 1)
            if len(data) != length:
                raise IOError(f"Expected {length} bytes from {url}, received {len(data)}")
            break
        except HTTPError as error:
            if attempt == 3 or (error.code not in (408, 429) and error.code < 500):
                raise
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2**attempt)

    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as cache_file:
        temporary = Path(cache_file.name)
        try:
            cache_file.write(data)
            cache_file.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return data


def _text(data: bytes) -> str:
    return data.decode("latin-1").strip()


def read_header(base_url: str, relative_path: str, cache_dir: Path) -> EDFHeader:
    """Fetch an EDF header. Preserve EDF+ non-signal fields without parsing as numbers."""
    url = f"{base_url.rstrip('/')}/{quote(relative_path.lstrip('/'), safe='/')}"
    fixed = _read_range(url, cache_dir, 0, 255)
    count = int(fixed[252:256])
    header_bytes = int(fixed[184:192])
    records = int(fixed[236:244])
    record_duration = Fraction(_text(fixed[244:252]))
    if (
        _text(fixed[:8]) != "0"
        or count <= 0
        or header_bytes != 256 * (1 + count)
        or records <= 0
        or record_duration <= 0
        or _text(fixed[192:236]).startswith("EDF+D")
    ):
        raise ValueError(f"Unsupported continuous EDF header for {relative_path}")
    signal_header = _read_range(url, cache_dir, 256, header_bytes - 1)
    position = 0

    def field(width: int) -> tuple[str, ...]:
        nonlocal position
        end = position + width * count
        values = tuple(_text(signal_header[i : i + width]) for i in range(position, end, width))
        position = end
        return values

    channels = field(16)
    field(80)  # Transducer.
    units = field(8)
    physical_min, physical_max = field(8), field(8)
    digital_min, digital_max = field(8), field(8)
    field(80)  # Prefiltering.
    samples = tuple(map(int, field(8)))
    if any(n <= 0 for n in samples):
        raise ValueError(f"Nonpositive EDF samples per record for {relative_path}")
    return EDFHeader(
        channels, units, samples, physical_min, physical_max, digital_min, digital_max, records,
        record_duration, header_bytes, _text(fixed[168:176]), _text(fixed[176:184]),
        hashlib.sha256(fixed + signal_header).hexdigest(),
    )


def read_excerpt(
    base_url: str,
    relative_path: str,
    cache_dir: Path,
    header: EDFHeader,
    start: int,
    duration: int,
    channel_indices: Sequence[int],
) -> tuple[np.ndarray, str]:
    """Return selected equally sampled channels in µV and the data range SHA-256."""
    end = start + duration
    if start < 0 or duration <= 0 or end > header.duration:
        raise ValueError(f"Excerpt [{start}, {end}) exceeds EDF {relative_path}")
    if len(channel_indices) == 0 or any(index < 0 or index >= len(header.channels) for index in channel_indices):
        raise ValueError("Select valid EDF channel indices")
    frequencies = {header.samples_per_record[index] / header.record_duration for index in channel_indices}
    if len(frequencies) != 1:
        raise ValueError(f"Selected channels have different sample rates in {relative_path}")
    frequency, = frequencies
    if (start * frequency).denominator != 1 or (duration * frequency).denominator != 1:
        raise ValueError(f"Requested excerpt is not on the selected sample grid in {relative_path}")

    first_record = start // header.record_duration
    last_record = -(-end // header.record_duration)
    first_byte = header.header_bytes + first_record * header.record_bytes
    last_byte = header.header_bytes + last_record * header.record_bytes - 1
    url = f"{base_url.rstrip('/')}/{quote(relative_path.lstrip('/'), safe='/')}"
    data = _read_range(url, cache_dir, first_byte, last_byte)
    records = np.frombuffer(data, dtype="<i2").reshape(last_record - first_record, -1)
    sample_offset = int((start - first_record * header.record_duration) * frequency)
    sample_count = int(duration * frequency)
    channel_offsets = np.cumsum((0, *header.samples_per_record))
    output = np.empty((len(channel_indices), sample_count), dtype=np.float32)
    unit_scale = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "mv": 1e3, "v": 1e6, "nv": 1e-3}
    for row, index in enumerate(channel_indices):
        unit = header.units[index].casefold()
        if unit not in unit_scale:
            raise ValueError(f"Unsupported physical unit {unit!r} for {header.channels[index]} in {relative_path}")
        phy_min, phy_max = float(header.physical_min[index]), float(header.physical_max[index])
        dig_min, dig_max = int(header.digital_min[index]), int(header.digital_max[index])
        if not np.isfinite((phy_min, phy_max)).all() or phy_max == phy_min or dig_max <= dig_min:
            raise ValueError(f"Invalid calibration for {header.channels[index]} in {relative_path}")
        values = records[:, channel_offsets[index] : channel_offsets[index + 1]].ravel()
        gain = (phy_max - phy_min) / (dig_max - dig_min)
        values = values[sample_offset : sample_offset + sample_count].astype(np.float64)
        output[row] = ((values - dig_min) * gain + phy_min) * unit_scale[unit]
    return output, hashlib.sha256(data).hexdigest()
