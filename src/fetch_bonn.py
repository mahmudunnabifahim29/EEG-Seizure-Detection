"""Download the original Bonn EEG archives from the University Hospital Bonn."""

import argparse
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

BASE_URL = "https://www.ukbonn.de/site/assets/files"
ARCHIVES = {"Z": 21874, "O": 21872, "N": 21871, "F": 21870, "S": 21875}


def fetch_bonn(output: Path) -> None:
    """Validate each archive before extracting its recording files."""
    for prefix, archive_id in ARCHIVES.items():
        with urlopen(f"{BASE_URL}/{archive_id}/{prefix.lower()}.zip", timeout=30) as response:
            content = BytesIO(response.read())
        with ZipFile(content) as archive:
            members = {}
            for member in archive.namelist():
                name = Path(member).name.upper()
                if re.fullmatch(rf"{prefix}\d{{3}}\.TXT", name):
                    filename = f"{name[:-4]}.txt"
                    if filename in members:
                        raise ValueError(f"Duplicate recording in {prefix}.zip: {filename}")
                    payload = archive.read(member)
                    samples = payload.split()
                    if len(samples) not in (4096, 4097):
                        raise ValueError(f"{filename} has {len(samples)} samples")
                    for sample in samples:
                        int(sample)
                    members[filename] = payload
        if len(members) != 100:
            raise ValueError(f"Expected 100 recordings in {prefix}.zip, found {len(members)}")
        folder = output / prefix
        folder.mkdir(parents=True, exist_ok=True)
        for name, payload in members.items():
            (folder / name).write_bytes(payload)
        print(f"{prefix}: {len(members)} recordings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    fetch_bonn(parser.parse_args().output)
