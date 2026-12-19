"""Plain download helpers shared by the outcome-data fetchers in this folder.

Every raw file lands in data/raw/outcomes/<source>/ beside a MANIFEST.csv with
the same columns as data/raw/qcew_episode_2025_2026/MANIFEST.csv.
"""

from __future__ import annotations

import csv
import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MANIFEST_COLUMNS = ["file", "url", "bytes", "sha256", "last_modified", "retrieved_utc"]


def acquire_enabled() -> bool:
    """Live requests run only when H2A_ACQUIRE_OUTCOMES=1."""
    return os.getenv("H2A_ACQUIRE_OUTCOMES", "0") == "1"


def make_session(user_agent: str | None = None) -> requests.Session:
    retry = Retry(
        total=4,
        backoff_factor=2.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    if user_agent is not None:
        session.headers["User-Agent"] = user_agent
    return session


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(raw_dir: Path) -> dict[str, dict[str, str]]:
    manifest_path = raw_dir / "MANIFEST.csv"
    if not manifest_path.exists():
        return {}
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        return {row["file"]: row for row in csv.DictReader(handle)}


def write_manifest(raw_dir: Path, rows: dict[str, dict[str, str]]) -> None:
    manifest_path = raw_dir / "MANIFEST.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for name in sorted(rows):
            writer.writerow(rows[name])


def record_file(raw_dir: Path, file_name: str, url: str, last_modified: str = "") -> None:
    """Add or replace one manifest row for a file already on disk."""
    path = raw_dir / file_name
    rows = read_manifest(raw_dir)
    rows[file_name] = {
        "file": file_name,
        "url": url,
        "bytes": str(path.stat().st_size),
        "sha256": sha256_file(path),
        "last_modified": last_modified,
        "retrieved_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_manifest(raw_dir, rows)


def download(
    session: requests.Session,
    url: str,
    raw_dir: Path,
    file_name: str,
    *,
    timeout: int = 180,
) -> str:
    """Download one file unless it is already present with a manifest row.

    Returns "cached", "downloaded", or "failed: <reason>". A failed request
    leaves no partial file and no manifest row. An existing file is never
    overwritten; delete it and its manifest row to fetch it again.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / file_name
    if path.exists() and file_name in read_manifest(raw_dir):
        return "cached"
    part = path.with_name(path.name + ".part")
    try:
        with session.get(url, stream=True, timeout=timeout) as response:
            if response.status_code != 200:
                return f"failed: HTTP {response.status_code}"
            with open(part, "wb") as handle:
                handle.writelines(response.iter_content(chunk_size=1 << 20))
            last_modified = response.headers.get("Last-Modified", "")
    except requests.RequestException as error:
        part.unlink(missing_ok=True)
        return f"failed: {type(error).__name__}"
    part.replace(path)
    record_file(raw_dir, file_name, url, last_modified)
    return "downloaded"


def print_plan(source: str, targets: list[tuple[str, str]], raw_dir: Path) -> None:
    """Print the dry plan: endpoint, request count, targets, overwrite rule."""
    have = read_manifest(raw_dir)
    missing = [name for name, _ in targets if name not in have]
    print(f"[{source}] {len(targets)} files; {len(missing)} not yet downloaded")
    print(f"[{source}] destination: {raw_dir}")
    print(f"[{source}] existing files are kept; one GET per missing file, 4 retries")
    for name, url in targets:
        state = "have" if name in have else "need"
        print(f"  {state}  {name}  <-  {url}")
    if missing and not acquire_enabled():
        print(f"[{source}] dry plan only. Set H2A_ACQUIRE_OUTCOMES=1 to download.")


def read_xlsx_strings(path: Path):
    """Read the first sheet of a workbook with every column as a string.

    Column names are lower-cased with spaces turned into underscores. Raw
    values are kept as text so no code or identifier is coerced to a number.
    """
    import polars as pl

    frame = pl.read_excel(path, engine="calamine", infer_schema_length=0)
    renamed = {name: name.strip().lower().replace(" ", "_") for name in frame.columns}
    return frame.rename(renamed).with_columns(pl.all().cast(pl.String))


def record_files(raw_dir: Path, file_urls: dict[str, str]) -> None:
    """Add or replace manifest rows for many files in one pass.

    The URL stored must never contain a credential.
    """
    rows = read_manifest(raw_dir)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for file_name, url in file_urls.items():
        path = raw_dir / file_name
        rows[file_name] = {
            "file": file_name,
            "url": url,
            "bytes": str(path.stat().st_size),
            "sha256": sha256_file(path),
            "last_modified": "",
            "retrieved_utc": stamp,
        }
    write_manifest(raw_dir, rows)
