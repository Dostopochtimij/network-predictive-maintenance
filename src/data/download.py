"""Download NASA C-MAPSS FD001 files (train, test, RUL ground truth) into data/raw."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from src.utils.config import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_NAME = "train_FD001.txt"
TEST_NAME = "test_FD001.txt"
RUL_NAME = "RUL_FD001.txt"
FD001_FILES = (TRAIN_NAME, TEST_NAME, RUL_NAME)

# Official NASA distribution: data.gov catalog downloadURL, then the PCoE S3 archive.
ARCHIVES = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
]


def _download_bytes(url: str, timeout: int = 180) -> bytes:
    req = Request(url, headers={"User-Agent": "pdm-final-task/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _extract(data: bytes, names: tuple[str, ...], dest_dir: Path) -> set[str]:
    """Extract the requested files; the PCoE archive nests CMAPSSData.zip inside."""
    found: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in names:
                (dest_dir / name).write_bytes(zf.read(member))
                found.add(name)
        for nested in (m for m in zf.namelist() if m.lower().endswith(".zip")):
            if found >= set(names):
                break
            found |= _extract(zf.read(nested), names, dest_dir)
    return found


def ensure_cmapss_files(names: tuple[str, ...] = FD001_FILES, force: bool = False) -> dict[str, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = tuple(n for n in names if force or not (RAW_DIR / n).exists() or (RAW_DIR / n).stat().st_size == 0)
    errors = []
    for url in ARCHIVES if missing else []:
        try:
            missing = tuple(set(missing) - _extract(_download_bytes(url), missing, RAW_DIR))
            if not missing:
                break
        except Exception as exc:  # noqa: BLE001 - try the next source
            errors.append(f"{url}: {exc}")
    if missing:
        raise FileNotFoundError(f"C-MAPSS files {missing} not found locally and could not be downloaded: {errors}")
    return {n: RAW_DIR / n for n in names}


def ensure_cmapss_fd001(force: bool = False) -> Path:
    return ensure_cmapss_files((TRAIN_NAME,), force=force)[TRAIN_NAME]


if __name__ == "__main__":
    for name, path in ensure_cmapss_files().items():
        print(f"{name}: {path} ({path.stat().st_size} bytes)")
