"""Freeze the XL holdouts and compare the two source checkpoints on development states."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from .cube import MOVES, apply_moves, is_solved
from .dataset import load_dataset
from .evaluate_search import _file_hash, _manifest_exclusion, _require_fingerprints
from .project import validate_project_checkpoint
from .search_validation import (
    build_search_validation_suite, evaluate_search_sample, search_validation_settings,
    validate_search_suite,
)
from .train import load_checkpoint


DATASET = Path("data/processed/shallow-depth5.npz")
TRAINING_MANIFEST = Path("runs/xl-value/manifest.json")
CANDIDATES = (
    (5000, Path("runs/xl-value/best-search.pt"),
     "a462d10b4804edd5f4171d61159573b2e15e0fb81b9fcadd8b79f0a16b2a6f0c"),
    (60000, Path("runs/xl-value/last.pt"),
     "0500069dafc0276fee002bbbdf9d0db6b447b56e8b267d155ce1bdce519ec2cc"),
)
BUDGET = {"max_seconds": 60, "max_expansions": 200_000,
          "heuristic_weight": 5.0, "expansion_batch_size": 128}
DEVELOPMENT_DEPTHS = [10, 14, 20, 30, 100, 1000]
FINAL_DEPTHS = [10, 14, 20, 25, 30, 100, 1000]
PRIMARY_DEPTHS = [100, 1000]
SCREEN_PER_DEPTH = 8
DEVELOPMENT_PER_DEPTH = 20
PRESET = {"search_strategy": "bidirectional", "screen_per_depth": SCREEN_PER_DEPTH,
          "primary_depths": PRIMARY_DEPTHS, "screen_tie_margin": 2, "expanded_tie_margin": 4}


def _settings(seed: int, depths: list[int], samples: int) -> dict:
    return search_validation_settings({"search_validation": {
        "seed": seed, "depths": depths, "samples_per_depth": samples, **BUDGET,
    }})


def _candidate_records() -> list[dict]:
    return [{"step": step, "path": path.as_posix(), "sha256": digest}
            for step, path, digest in CANDIDATES]


def _inputs():
    data = load_dataset(DATASET)
    metadata = data["metadata"]
    exact_keys = frozenset(row.tobytes() for row in data["states"])
    old_keys, old = _manifest_exclusion(TRAINING_MANIFEST, metadata, {}, exact_keys)
    return metadata, exact_keys, old_keys, old


def _manifest_hash(manifest: dict) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: dict, *, create: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            if not create:
                temporary.replace(path)
            elif os.name == "nt":
                temporary.rename(path)
            else:
                path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_xl_suites(output: str | Path) -> dict:
    """Create one immutable manifest without loading checkpoints or running search."""
    output = Path(output)
    metadata, exact_keys, old_keys, old = _inputs()
    excluded = exact_keys | old_keys
    development = build_search_validation_suite(
        _settings(4212, DEVELOPMENT_DEPTHS, DEVELOPMENT_PER_DEPTH), excluded)
    dev_keys = validate_search_suite(development, excluded)
    final = build_search_validation_suite(_settings(4211, FINAL_DEPTHS, 10), excluded | dev_keys)
    final_keys = validate_search_suite(final, excluded | dev_keys)
    # The legacy selection field describes a different experiment.
    del development["selection"], final["selection"]
    manifest = {
        "format_version": 1, "dataset": metadata, "old_validation": old,
        "protocol": PRESET, "candidates": _candidate_records(),
        "development": development, "final_acceptance": final,
        "excluded_counts": {"exact": len(exact_keys), "old_validation": len(old_keys),
                            "development": len(dev_keys), "final_acceptance": len(final_keys)},
    }
    manifest["manifest_sha256"] = _manifest_hash(manifest)
    _write_json(output, manifest, create=True)
    return {"output": str(output), "manifest_sha256": manifest["manifest_sha256"],
            "development_samples": len(development["samples"]),
            "development_sha256": development["sha256"], "final_samples": len(final["samples"]),
            "final_sha256": final["sha256"], "excluded_counts": manifest["excluded_counts"]}


def _load_manifest(path: Path) -> tuple[dict, dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    digest = manifest.get("manifest_sha256")
    if manifest.get("format_version") != 1 or digest != _manifest_hash({
            key: value for key, value in manifest.items() if key != "manifest_sha256"}):
        raise ValueError("XL holdout manifest fingerprint differs from its contents")
    metadata, exact, old_keys, old = _inputs()
    _require_fingerprints(manifest["dataset"], metadata, "XL holdout manifest", "sha256", "split_sha256")
    if (manifest["old_validation"] != old or manifest["protocol"] != PRESET
            or manifest["candidates"] != _candidate_records()
            or manifest["development"]["settings"] != _settings(4212, DEVELOPMENT_DEPTHS, DEVELOPMENT_PER_DEPTH)
            or manifest["final_acceptance"]["settings"] != _settings(4211, FINAL_DEPTHS, 10)):
        raise ValueError("XL holdout manifest differs from the fixed development protocol")
    dev_keys = validate_search_suite(manifest["development"], exact | old_keys)
    validate_search_suite(manifest["final_acceptance"], exact | old_keys | dev_keys)
    return manifest, metadata


def _load_candidates(device_name: str, metadata: dict, old_suite_sha256: str) -> dict:
    candidates = {}
    for step, path, digest in CANDIDATES:
        if _file_hash(path) != digest:
            raise ValueError(f"XL candidate fingerprint differs from the training record: {path}")
        model, device, checkpoint = load_checkpoint(path, device_name)
        if _file_hash(path) != digest:
            raise ValueError(f"XL candidate changed while loading: {path}")
        validate_project_checkpoint(checkpoint)
        _require_fingerprints(checkpoint, metadata, "XL candidate")
        if (checkpoint.get("step") != step or
                checkpoint.get("search_validation", {}).get("suite_sha256") != old_suite_sha256):
            raise ValueError(f"XL candidate differs from its training provenance: {path}")
        candidates[str(step)] = model.eval(), device
    return candidates


def _comparison(results: list, n: int, steps: list[str]) -> dict:
    pairs = {row["state_sha256"]: {} for row in results}
    for row in results:
        pairs[row["state_sha256"]][row["step"]] = row
    if any(set(pair) != set(steps) for pair in pairs.values()):
        raise ValueError("Development comparison requires both checkpoints on each state")
    first, second = steps
    groups = {str(depth): {step: sum(row["solved"] for row in results
                                    if row["step"] == step and row["generating_depth"] == depth)
                           for step in steps} for depth in DEVELOPMENT_DEPTHS}
    primary = {step: sum(groups[str(depth)][step] for depth in PRIMARY_DEPTHS) for step in steps}
    total = {step: sum(group[step] for group in groups.values()) for step in steps}
    common = [pair for pair in pairs.values() if all(row["solved"] for row in pair.values())]
    expansions = {step: sum(pair[step]["expanded"] for pair in common) for step in steps}
    net = primary[second] - primary[first]
    margin = PRESET["screen_tie_margin" if n == SCREEN_PER_DEPTH else "expanded_tie_margin"]
    tied = abs(net) <= margin
    winner = max(steps, key=lambda step: primary[step]) if not tied else None
    return {"samples_per_depth": n, "per_generating_depth": groups,
            "primary_rate": {step: primary[step] / (n * len(PRIMARY_DEPTHS)) for step in steps},
            "overall_rate": {step: total[step] / (n * len(DEVELOPMENT_DEPTHS)) for step in steps},
            "primary_net_successes_later_minus_earlier": net, "primary_tie": tied,
            "only_solved": {step: total[step] - len(common) for step in steps},
            "common_successes": len(common), "common_success_expansions": expansions,
            "training_start_step": int(winner or max(
                steps, key=lambda step: (total[step], -expansions[step], -int(step))))}


def _run_pairs(rows: list, steps: list[str], models: dict, settings: dict,
               report: dict, output: Path) -> None:
    # Swap the evaluation order between successive states to balance device drift.
    schedule = [(row, step) for index, row in enumerate(rows)
                for step in (steps if index % 2 == 0 else reversed(steps))]
    results = report["results"]
    for record, (row, step) in zip(results, schedule):
        if record.get("step") != step or any(record.get(key) != row[key] for key in (
                "generating_depth", "sample", "state_sha256")):
            raise ValueError("Existing XL development results do not match the frozen evaluation order")
        moves, solved = record.get("moves"), record.get("solved")
        if (type(solved) is not bool or record.get("replay_verified") is not solved
                or not isinstance(moves, list) or any(move not in MOVES for move in moves)
                or bool(moves) != solved):
            raise ValueError("Existing XL development result has invalid replay metadata")
        if solved:
            state = np.frombuffer(bytes.fromhex(row["state_hex"]), dtype=np.uint8)
            if not is_solved(apply_moves(state, moves)):
                raise ValueError("Existing XL development result fails replay verification")
    for row, step in schedule[len(results):]:
        model, device = models[step]
        record = evaluate_search_sample(model, device, row, settings, search_strategy="bidirectional")
        results.append({"step": step, **record, "replay_verified": record["solved"]})
        _write_json(output, report)
        print(f"{len(results)} runs recorded | {step} | {row['generating_depth']}/{row['sample']} | "
              f"{record['reason']} | {record['seconds']:.2f}s", file=sys.stderr, flush=True)


def compare_xl_checkpoints(manifest_path: str | Path, output: str | Path, device_name: str) -> dict:
    """Run or resume the paired screen, expanding only when the primary margin calls for it."""
    manifest_path, output = Path(manifest_path), Path(output)
    if output.resolve() in {path.resolve() for path in (
            manifest_path, DATASET, TRAINING_MANIFEST, *(path for _, path, _ in CANDIDATES))}:
        raise ValueError("XL development output must be distinct from its input files")
    manifest, metadata = _load_manifest(manifest_path)
    models = _load_candidates(device_name, metadata, manifest["old_validation"]["suite_sha256"])
    steps = list(models)
    header = {"format_version": 1, "manifest_sha256": manifest["manifest_sha256"],
              "development_sha256": manifest["development"]["sha256"],
              "candidates": manifest["candidates"], "protocol": PRESET, "budget": BUDGET,
              "device": str(models[steps[0]][1])}
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in header.items()):
            raise ValueError("Existing XL development report has a different protocol, device or input identity")
    else:
        report = {**header, "status": "screening", "results": []}
        _write_json(output, report, create=True)
    suite = manifest["development"]
    screen = [row for row in suite["samples"] if row["sample"] < SCREEN_PER_DEPTH]
    _run_pairs(screen, steps, models, suite["settings"], report, output)
    screen_count = len(screen) * len(steps)
    report["screen"] = _comparison(report["results"][:screen_count], SCREEN_PER_DEPTH, steps)
    if report["screen"]["primary_tie"]:
        report["status"] = "expanding"
        reserve = [row for row in suite["samples"] if row["sample"] >= SCREEN_PER_DEPTH]
        if len(report["results"]) > len(suite["samples"]) * len(steps):
            raise ValueError("Existing XL development report contains unexpected results")
        _run_pairs(screen + reserve, steps, models, suite["settings"], report, output)
        report["expanded"] = _comparison(report["results"], DEVELOPMENT_PER_DEPTH, steps)
    elif len(report["results"]) != screen_count:
        raise ValueError("Existing XL development report contains unexpected expansion results")
    report["status"] = "complete"
    _write_json(output, report)
    return {"output": str(output), "screen": report["screen"], "expanded": report.get("expanded")}
