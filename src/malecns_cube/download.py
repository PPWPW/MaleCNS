"""Explicit official downloads; no automatic download on import."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import urllib.request

BASE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "neurotransmitters": "body-neurotransmitters-male-cns-v1.0.feather",
    "weights": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
}


def download_data(output: str | Path, metadata_only: bool = False) -> dict:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for key, filename in FILES.items():
        if metadata_only and key == "weights":
            continue
        destination = directory / filename
        if destination.exists():
            print(f"Using existing {destination}", flush=True)
        else:
            partial = destination.with_suffix(destination.suffix + ".part")
            print(f"Downloading {filename}", flush=True)
            with urllib.request.urlopen(BASE_URL + filename, timeout=60) as response:
                expected = int(response.headers.get("Content-Length", 0))
                size, next_report = 0, 64 * 1024 * 1024
                with partial.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
                        size += len(chunk)
                        if size >= next_report:
                            print(f"  {size / 1024**2:.0f} MiB", flush=True)
                            next_report += 64 * 1024 * 1024
                if expected and size != expected:
                    raise OSError(f"Incomplete download: {size} of {expected} bytes")
            partial.replace(destination)
        digest = hashlib.sha256()
        with destination.open("rb") as handle:
            while chunk := handle.read(4 * 1024 * 1024):
                digest.update(chunk)
        records.append({"file": filename, "url": BASE_URL + filename,
                        "bytes": destination.stat().st_size, "sha256": digest.hexdigest()})
    manifest = {"dataset": "MaleCNS v1.0", "license": "CC-BY-4.0",
                "source": "https://male-cns.janelia.org/download/", "files": records}
    (directory / "download-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
