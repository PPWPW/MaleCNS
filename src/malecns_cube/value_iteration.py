"""Course-scale fitted value iteration, with exact anchors and resumable state.

Scramble lengths control sampling only. They are never distance labels.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import torch
from torch.nn import functional as F

from .cube import MOVES, PERMUTATIONS, SOLVED
from .dataset import load_dataset
from .search_validation import (
    build_search_validation_suite, evaluate_search_validation, SEARCH_SELECTION,
    search_validation_rank, search_validation_settings, suite_forbidden_keys,
)
from .train import distance_metrics, load_checkpoint, seed_everything


_HASH_WEIGHTS = np.fromiter(
    ((0x9E3779B97F4A7C15 * (index + 1) + 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
     for index in range(54)),
    dtype=np.uint64, count=54,
)
_FORBIDDEN_HASH_CACHE: tuple[int, np.ndarray] | None = None


def _forbidden_hashes(forbidden_keys: frozenset[bytes]) -> np.ndarray:
    global _FORBIDDEN_HASH_CACHE
    ident = id(forbidden_keys)
    if _FORBIDDEN_HASH_CACHE is not None and _FORBIDDEN_HASH_CACHE[0] == ident:
        return _FORBIDDEN_HASH_CACHE[1]
    raw = np.frombuffer(b"".join(forbidden_keys), dtype=np.uint8).reshape(len(forbidden_keys), 54)
    hashes = np.unique(raw.astype(np.uint64) @ _HASH_WEIGHTS)
    _FORBIDDEN_HASH_CACHE = (ident, hashes)
    return hashes


def sample_scrambled_states(rng, count: int, max_depth: int,
                            forbidden_keys=frozenset(), max_rounds: int = 128):
    """Reject held-out parents AND successors before any network sees them.

    Returns states, generating lengths (upper bounds), and rejected candidates.
    Consecutive turns of the same face are avoided, but other cancellations can
    still occur. The accepted distribution changes under held-out filtering.
    """
    if count < 1 or max_depth < 1 or max_rounds < 1:
        raise ValueError("count, max_depth and max_rounds must be positive")
    accepted, lengths, rejected = [], [], 0
    use_hash_filter = isinstance(forbidden_keys, frozenset) and len(forbidden_keys) >= 256
    hash_table = _forbidden_hashes(forbidden_keys) if use_hash_filter else None
    for _ in range(max_rounds):
        pool_size = max(32, 2 * (count - len(accepted)))
        bounds = rng.integers(1, max_depth + 1, size=pool_size)
        pool = np.tile(SOLVED, (pool_size, 1))
        previous_face = np.full(pool_size, -1, dtype=np.int64)
        for offset in range(int(bounds.max())):
            active = np.flatnonzero(bounds > offset)
            if offset == 0:
                faces = rng.integers(0, 6, size=len(active))
            else:
                choices = rng.integers(0, 5, size=len(active))
                faces = choices + (choices >= previous_face[active])
            actions = 3 * faces + rng.integers(0, 3, size=len(active))
            pool[active] = np.take_along_axis(pool[active], PERMUTATIONS[actions], axis=1)
            previous_face[active] = faces
        suspect = None
        if hash_table is not None:
            family = np.concatenate((pool[:, None, :], pool[:, PERMUTATIONS]), axis=1)
            hashes = family.reshape(-1, 54).astype(np.uint64) @ _HASH_WEIGHTS
            suspect = np.isin(hashes, hash_table).reshape(pool_size, 19).any(axis=1)
        for idx, (state, bound) in enumerate(zip(pool, bounds)):
            if suspect is not None and not suspect[idx]:
                accepted.append(state.copy())
                lengths.append(int(bound))
                if len(accepted) == count:
                    return np.stack(accepted), np.asarray(lengths, dtype=np.int64), rejected
                continue
            if (state.tobytes() in forbidden_keys
                    or (forbidden_keys and any(child.tobytes() in forbidden_keys
                                              for child in state[PERMUTATIONS]))):
                rejected += 1
                continue
            accepted.append(state.copy())
            lengths.append(int(bound))
            if len(accepted) == count:
                return np.stack(accepted), np.asarray(lengths, dtype=np.int64), rejected
    raise ValueError("Unable to sample a full batch without held-out states/successors. "
                     "Increase sampling depth or max_rounds; isolation was not relaxed.")


@torch.no_grad()
def bellman_targets(target_model, states: np.ndarray, device, batch_size: int = 256):
    """Undiscounted HTM backup; override both terminal parents and children."""
    states = np.asarray(states, dtype=np.uint8)
    if states.ndim != 2 or states.shape[1] != 54 or batch_size < 1:
        raise ValueError("Expected [batch, 54] states and positive target batch_size")
    if not len(states):
        return torch.empty(0, dtype=torch.float32, device=device)
    children = states[:, PERMUTATIONS].reshape(-1, 54)
    target_model.eval()
    target_device = torch.device(device)
    use_fp16 = (target_device.type == "cuda"
                and hasattr(target_model, "forward_fp16")
                and getattr(target_model, "propagation", None) == "dense")
    infer = target_model.forward_fp16 if use_fp16 else target_model
    solved_gpu = torch.as_tensor(SOLVED, device=target_device)
    values = []
    for start in range(0, len(children), batch_size):
        batch = torch.as_tensor(children[start:start + batch_size], dtype=torch.uint8, device=target_device)
        prediction = infer(batch)
        goal = (batch == solved_gpu).all(dim=1)
        values.append(torch.where(goal, torch.zeros_like(prediction), prediction))
    child_values = torch.cat(values).reshape(len(states), len(MOVES))
    if not torch.isfinite(child_values).all():
        raise RuntimeError("Non-finite target predictions; no invalid update was saved")
    targets = 1.0 + child_values.min(dim=1).values
    goal = torch.tensor((states == SOLVED).all(axis=1), device=target_device)
    return torch.where(goal, torch.zeros_like(targets), targets)


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _save_checkpoint(path: Path, checkpoint):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def _save_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _settings(config, steps_override):
    settings = {
        "seed": 42, "device": "auto", "cpu_threads": 4, "steps": 10000,
        "batch_size": 256, "learning_rate": 0.0001, "anchor_fraction": 0.25,
        "target_batch_size": 256, "target_update_interval": 100,
        "eval_interval": 100, "gradient_clip": 1.0,
        **config["training"],
    }
    sampling = {"initial_max_depth": 4, "max_depth": 12,
                "increment_every": 1000, "max_rounds": 128, **config.get("sampling", {})}
    if steps_override is not None:
        settings["steps"] = steps_override
    for name in ("cpu_threads", "steps", "batch_size", "target_batch_size",
                 "target_update_interval", "eval_interval"):
        value = settings[name]
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in sampling.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"sampling.{name} must be a positive integer")
    if settings["batch_size"] < 2 or not 0 < settings["anchor_fraction"] < 1:
        raise ValueError("Need batch_size >= 2 and 0 < anchor_fraction < 1")
    for name in ("learning_rate", "gradient_clip"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if "amp" in settings and type(settings["amp"]) is not bool:
        raise ValueError("training.amp must be a boolean")
    if "min_learning_rate" in settings:
        min_lr = settings["min_learning_rate"]
        if isinstance(min_lr, bool) or not np.isfinite(min_lr) or not 0 < min_lr <= settings["learning_rate"]:
            raise ValueError("min_learning_rate must be in (0, learning_rate]")
    if (type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32
            or sampling["initial_max_depth"] > sampling["max_depth"]):
        raise ValueError("Invalid seed or initial_max_depth > max_depth")
    if not settings.get("init_checkpoint") or not settings.get("output"):
        raise ValueError("training.init_checkpoint and training.output are required")
    return settings, sampling


def train_value(config_path: str | Path, device_override: str | None = None,
                steps_override: int | None = None, output_override: str | None = None,
                resume_path: str | Path | None = None) -> dict:
    """Warm start from supervised weights; resume ONLY from a full last.pt."""
    with Path(config_path).open("rb") as handle:
        config = tomllib.load(handle)
    settings, sampling = _settings(config, steps_override)
    search_settings = search_validation_settings(config)
    seed_everything(settings["seed"])
    data = load_dataset(config["data"]["dataset"])
    device_name = device_override or settings["device"]
    model, device, initial = load_checkpoint(settings["init_checkpoint"], device_name)
    torch.set_num_threads(settings["cpu_threads"])
    if (initial["dataset_sha256"] != data["metadata"]["sha256"]
            or initial.get("dataset_split_sha256") != data["metadata"]["split_sha256"]):
        raise ValueError("Initial checkpoint must record the same exact dataset and split")
    output = Path(output_override or settings["output"]).resolve()
    protocol = {
        "algorithm": "anchored fitted value iteration v1", "metric": "face-turn",
        "dataset_sha256": data["metadata"]["sha256"],
        "dataset_split_sha256": data["metadata"]["split_sha256"],
        "init_checkpoint_sha256": hashlib.sha256(Path(settings["init_checkpoint"]).read_bytes()).hexdigest(),
        "training": {key: value for key, value in settings.items()
                     if key not in ("steps", "output", "device", "cpu_threads", "init_checkpoint")},
        "sampling": sampling, "held_out_policy": "exclude Bellman parents and all 18 successors",
    }
    search_suite = None
    if search_settings is not None:
        exact_keys = frozenset(row.tobytes() for row in data["states"])
        search_suite = build_search_validation_suite(search_settings, exact_keys)
        protocol["search_validation"] = {
            "settings": search_settings, "suite_sha256": search_suite["sha256"],
            "selection": SEARCH_SELECTION,
        }
    train_ids = data["train"]
    labels = data["distances"][train_ids].astype(int)
    if not np.any((data["states"][train_ids] == SOLVED).all(axis=1) & (labels == 0)):
        raise ValueError("Exact training split must contain the solved zero-distance anchor")
    counts = np.bincount(labels)
    anchor_probability = 1.0 / counts[labels]
    anchor_probability /= anchor_probability.sum()
    held_out = np.concatenate((data["val"], data["test"]))
    forbidden_keys = frozenset(row.tobytes() for row in data["states"][held_out])
    if search_suite is not None:
        forbidden_keys |= suite_forbidden_keys(search_suite)
    anchor_count = max(1, min(settings["batch_size"] - 1,
                              round(settings["batch_size"] * settings["anchor_fraction"])))
    bellman_count = settings["batch_size"] - anchor_count
    rng = np.random.default_rng(settings["seed"])
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=settings["learning_rate"])
    use_amp = bool(settings.get("amp") and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["steps"], eta_min=settings["min_learning_rate"])
        if "min_learning_rate" in settings else None)
    target = deepcopy(model).eval().requires_grad_(False)
    step, best_step, previous_seconds, previous_peak = 0, 0, 0.0, 0.0
    best_checkpoint = None
    best_search_checkpoint, best_search_result, current_search_result = None, None, None
    best_search_step, current_search_step = None, None
    resume = None
    if resume_path is not None:
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        state = resume.get("training_state")
        if state is None or resume.get("learning") != protocol["algorithm"]:
            raise ValueError("Resume requires a value-iteration last.pt with full training state")
        if state["protocol"] != protocol:
            raise ValueError("Resume training protocol differs; use a new output and warm start")
        if state["run_directory"] != str(output) or not (output / "manifest.json").is_file():
            raise ValueError("Resume must use the original output directory and manifest")
        step = int(resume["step"])
        if settings["steps"] <= step:
            raise ValueError("Requested total steps must exceed the resume checkpoint step")
        model.load_state_dict(resume["state_dict"])
        target.load_state_dict(state["target_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng_state"]
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        best_mae, best_step = state["best_val_mae"], state["best_step"]
        current_val_mae = resume["val_mae"]
        best_checkpoint = state.get("best_checkpoint")
        if (best_checkpoint is None or best_checkpoint["step"] != best_step
                or best_checkpoint["val_mae"] != best_mae):
            raise ValueError("Resume checkpoint lacks a consistent committed best-model snapshot")
        if search_suite is not None:
            search_state = state.get("search_validation")
            if not isinstance(search_state, dict):
                raise ValueError("Resume checkpoint lacks committed search-validation state")
            best_search_checkpoint = search_state.get("best_checkpoint")
            best_search_result = search_state.get("best_result")
            best_search_step = search_state.get("best_step")
            current_search_result = search_state.get("current_result")
            current_search_step = search_state.get("current_step")
            if (best_search_checkpoint is None or best_search_result is None
                    or best_search_checkpoint["step"] != best_search_step
                    or best_search_checkpoint.get("search_validation") != best_search_result
                    or best_search_result.get("suite_sha256") != search_suite["sha256"]
                    or current_search_result is None
                    or current_search_result.get("suite_sha256") != search_suite["sha256"]
                    or not 0 <= best_search_step <= step
                    or not 0 <= current_search_step <= step):
                raise ValueError("Resume checkpoint lacks a consistent committed best-search snapshot")
        previous_seconds = state["seconds"]
        previous_peak = state["peak_cuda_memory_mib"] or 0.0
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol:
            raise ValueError("Resume output is incomplete or its manifest differs")
        if search_suite is not None and manifest.get("search_validation") != search_suite:
            raise ValueError("Resume search-validation suite differs from its manifest")
        # Recover best.pt from the same commit as last.pt. A crash can otherwise
        # leave a future best.pt next to an older training checkpoint.
        _save_checkpoint(output / "best.pt", best_checkpoint)
        if search_suite is not None:
            _save_checkpoint(output / "best-search.pt", best_search_checkpoint)
        # Discard progress logged after the last committed training checkpoint.
        log_path = output / "metrics.jsonl"
        lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
        kept = [line for line in lines if json.loads(line)["step"] <= step]
        log_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        manifest.setdefault("resumptions", []).append({"from_step": step, "device": str(device)})
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Training output already exists and is not empty; choose --output or --resume")
        output.mkdir(parents=True, exist_ok=True)
        best_mae = distance_metrics(model, data, "val", device)["mae"]
        current_val_mae = best_mae
        if not np.isfinite(best_mae):
            raise RuntimeError("Initial validation is non-finite")
        manifest = {
            "config": config, "protocol": protocol, "device": str(device),
            "torch_version": str(torch.__version__), "dataset": data["metadata"],
            "graph": initial["graph"]["metadata"] if initial["graph"] else None,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "batch_composition": {"bellman": bellman_count, "exact_anchor": anchor_count},
            "checkpoint_selection": "minimum exact held-out validation MAE, including warm start step 0",
            "learning": protocol["algorithm"], "resumptions": [],
        }
        if search_suite is not None:
            manifest["search_validation"] = search_suite
            manifest["search_checkpoint_selection"] = SEARCH_SELECTION
    manifest["requested_steps"] = settings["steps"]
    _save_json(output / "manifest.json", manifest)
    print(json.dumps({"event": "value_start", "step": step, "total_steps": settings["steps"],
                      "output": str(output), "device": str(device), "protocol": protocol}), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    def seconds():
        return previous_seconds + time.perf_counter() - started

    def peak():
        return (max(previous_peak, torch.cuda.max_memory_allocated(device) / 2**20)
                if device.type == "cuda" else None)

    def checkpoint(full=False):
        payload = {
            key: initial[key] for key in ("format_version", "kind", "model_args", "graph",
                                         "dataset_sha256", "dataset_split_sha256")
        }
        payload.update(state_dict=_cpu_tree(model.state_dict()), step=step,
                       val_mae=current_val_mae, seed=settings["seed"], learning=protocol["algorithm"])
        if initial.get("expansion_untrained"):
            payload["expansion_untrained"] = step == 0
        if "expansion_provenance" in initial:
            payload["expansion_provenance"] = initial["expansion_provenance"]
        if current_search_result is not None and current_search_step == step:
            payload["search_validation"] = current_search_result
        if full:
            payload["training_state"] = {
                "protocol": protocol, "run_directory": str(output),
                "target_state_dict": _cpu_tree(target.state_dict()),
                "optimizer": _cpu_tree(optimizer.state_dict()),
                "numpy_rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "best_val_mae": best_mae, "best_step": best_step,
                "best_checkpoint": best_checkpoint,
                "seconds": seconds(), "peak_cuda_memory_mib": peak(),
            }
            if search_suite is not None:
                payload["training_state"]["search_validation"] = {
                    "best_checkpoint": best_search_checkpoint, "best_result": best_search_result,
                    "best_step": best_search_step, "current_result": current_search_result,
                    "current_step": current_search_step,
                }
        return payload

    def log(record):
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)

    def validate_search():
        nonlocal best_search_checkpoint, best_search_result, best_search_step
        nonlocal current_search_result, current_search_step
        current_search_result = evaluate_search_validation(model, device, search_suite, current_val_mae)
        current_search_step = step
        selected = (
            best_search_result is None
            or (step > 0 and best_search_step == 0 and bool(initial.get("expansion_untrained")))
            or search_validation_rank(current_search_result) > search_validation_rank(best_search_result)
        )
        if selected:
            best_search_result, best_search_step = current_search_result, step
            best_search_checkpoint = checkpoint()
            _save_checkpoint(output / "best-search.pt", best_search_checkpoint)
        log({"event": "search_validation", "step": step, "seconds": seconds(),
             "selected": selected, "best_search_step": best_search_step,
             "search_validation": current_search_result})

    if resume is None:
        best_checkpoint = checkpoint()
        _save_checkpoint(output / "best.pt", best_checkpoint)
        log({"step": 0, "val_mae": best_mae, "seconds": seconds(), "event": "warm_start"})
        if search_suite is not None:
            validate_search()
        _save_checkpoint(output / "last.pt", checkpoint(full=True))
    totals = np.zeros(5, dtype=np.float64)
    interval_steps = 0
    while step < settings["steps"]:
        max_depth = min(sampling["max_depth"], sampling["initial_max_depth"]
                        + step // sampling["increment_every"])
        states, lengths, rejected = sample_scrambled_states(
            rng, bellman_count, max_depth, forbidden_keys, sampling["max_rounds"])
        backup = bellman_targets(target, states, device, settings["target_batch_size"])
        anchor_ids = rng.choice(train_ids, anchor_count, replace=True, p=anchor_probability)
        anchors = data["states"][anchor_ids].copy()
        truth = data["distances"][anchor_ids].copy()
        anchors[0], truth[0] = SOLVED, 0.0
        batch = torch.tensor(np.concatenate((states, anchors)), dtype=torch.uint8, device=device)
        anchor_truth = torch.tensor(truth, dtype=torch.float32, device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                prediction = model(batch)
                bellman_loss = F.mse_loss(prediction[:bellman_count], backup)
                anchor_loss = F.mse_loss(prediction[bellman_count:], anchor_truth)
                loss = (bellman_count * bellman_loss + anchor_count * anchor_loss) / len(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; resume from the last completed checkpoint")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=False)
            scaler.step(optimizer)
            scaler.update()
        else:
            prediction = model(batch)
            bellman_loss = F.mse_loss(prediction[:bellman_count], backup)
            anchor_loss = F.mse_loss(prediction[bellman_count:], anchor_truth)
            loss = (bellman_count * bellman_loss + anchor_count * anchor_loss) / len(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; resume from the last completed checkpoint")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        step += 1
        if step % settings["target_update_interval"] == 0:
            target.load_state_dict(model.state_dict())
        totals += [float(loss.detach()), float(bellman_loss.detach()), float(anchor_loss.detach()),
                   float(lengths.mean()), rejected]
        interval_steps += 1
        search_due = (search_suite is not None and
                      (step % search_settings["interval"] == 0 or step == settings["steps"]))
        if step % settings["eval_interval"] == 0 or step == settings["steps"] or search_due:
            validation = distance_metrics(model, data, "val", device)
            if not np.isfinite(validation["mae"]):
                raise RuntimeError("Non-finite validation; no invalid checkpoint was saved")
            current_val_mae = validation["mae"]
            if validation["mae"] < best_mae:
                best_mae, best_step = validation["mae"], step
                best_checkpoint = checkpoint()
                _save_checkpoint(output / "best.pt", best_checkpoint)
            average = totals / interval_steps
            log({"step": step, "train_mse": average[0], "bellman_mse": average[1],
                 "anchor_mse": average[2], "mean_scramble_length": average[3],
                 "mean_rejected_candidates": average[4], "sampling_max_depth": max_depth,
                 "val_mae": validation["mae"], "best_val_mae": best_mae,
                 "target_sync_step": step // settings["target_update_interval"] * settings["target_update_interval"],
                 "seconds": seconds()})
            if search_due:
                validate_search()
            _save_checkpoint(output / "last.pt", checkpoint(full=True))
            totals.fill(0)
            interval_steps = 0
    result = {
        "learning": protocol["algorithm"], "steps": step, "best_step": best_step,
        "best_val_mae": best_mae, "last_val_mae": current_val_mae, "checkpoint": str(output / "best.pt"),
        "last_checkpoint": str(output / "last.pt"), "seconds": seconds(),
        "training_states_per_second": step * settings["batch_size"] / seconds(),
        "peak_cuda_memory_mib": peak(),
        "graph_source": initial["graph"]["metadata"]["source"] if initial["graph"] else "MLP baseline",
    }
    if search_suite is not None:
        result.update(
            search_checkpoint=str(output / "best-search.pt"), best_search_step=best_search_step,
            best_search_validation=best_search_result, last_search_validation=current_search_result,
            search_validation_has_success_evidence=bool(best_search_result["solved"]),
        )
    _save_json(output / "summary.json", result)
    return result
