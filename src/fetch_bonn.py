"""Download and verify the original Bonn EEG recordings."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

BASE_URL = "https://www.ukbonn.de/site/assets/files"
# University Hospital Bonn archive IDs and SHA-256 of the sorted recording
# names concatenated with their binary SHA-256 digests.
ARCHIVES = {
    "Z": (21874, "586ba6c3fc35afcbbcdef65d01b7965941a4765cceb669520235ea6eca9cb7f8"),
    "O": (21872, "6126b257e84b6015852b60d426bad71c5b5b26c389d29d8857218d15ad46c1b8"),
    "N": (21871, "70bb32776dbf9e825637ca41046d0432758584a5b74b3567b540171ec9f27183"),
    "F": (21870, "95a6486b0c07d475d53db5c23b89cefc0cd811b7ff6da4d64b03387b77f8c70f"),
    "S": (21875, "714c870d0bd5a1d67edf78fb86b381b13f8f82b56d8011281badbf05018730f5"),
}


def recording_digest(recordings: dict[str, bytes]) -> str:
    """Hash exact file names and bytes, independently of ZIP metadata."""
    digest = sha256()
    for name, payload in sorted(recordings.items()):
        digest.update(name.encode("ascii"))
        digest.update(sha256(payload).digest())
    return digest.hexdigest()


def download_set(prefix: str, archive_id: int) -> dict[str, bytes]:
    """Extract recording payloads while rejecting duplicate member names."""
    archive_url = f"{BASE_URL}/{archive_id}/{prefix.lower()}.zip"
    with urlopen(archive_url, timeout=30) as response:
        content = BytesIO(response.read())
    recordings = {}
    with ZipFile(content) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name.upper()
            if re.fullmatch(rf"{prefix}[0-9]{{3}}\.TXT", name):
                filename = f"{name[:-4]}.txt"
                if filename in recordings:
                    raise ValueError(f"Duplicate recording in {archive_url}: {filename}")
                recordings[filename] = archive.read(member)
    return recordings


def fetch_bonn(output: Path, verify_only: bool = False) -> None:
    """Reuse verified sets and repair only missing or changed recordings."""
    for prefix, (archive_id, expected_digest) in ARCHIVES.items():
        names = {f"{prefix}{number:03d}.txt" for number in range(1, 101)}
        folder = output / prefix
        present = {path.name for path in folder.glob(f"{prefix}[0-9][0-9][0-9].txt")}
        if extra := present - names:
            raise ValueError(f"Unexpected recording names in {folder}: {', '.join(sorted(extra))}")
        local = {name: (folder / name).read_bytes() for name in present}
        if recording_digest(local) == expected_digest:
            print(f"{prefix}: 100 verified local recordings")
            continue

        if verify_only:
            raise ValueError(f"{folder} is missing recordings or differs from the pinned data")
        downloaded = download_set(prefix, archive_id)
        if downloaded.keys() != names or recording_digest(downloaded) != expected_digest:
            raise ValueError(f"Bonn archive {prefix} differs from the pinned recordings")

        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temporary:
            for name, payload in downloaded.items():
                if local.get(name) != payload:
                    staged = Path(temporary) / name
                    staged.write_bytes(payload)
                    staged.replace(folder / name)
        print(f"{prefix}: 100 verified recordings after download")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--verify-only", action="store_true", help="Verify local recordings without network access.")
    options = parser.parse_args()
    try:
        fetch_bonn(options.output, verify_only=options.verify_only)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
