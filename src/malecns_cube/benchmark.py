"""Reproducible multi-seed controls with identical held-out search states."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from .controls import rewire_graph
from .dataset import load_dataset
from .diagnostics import inspect_graph
from .graph import ConnectomeGraph, select_ports
from .search import solve
from .train import distance_metrics, load_checkpoint, predict, train


def _save_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def select_solver_states(data: dict, samples: int, seed: int = 20261012) -> list[int]:
    """Cycle exact distance strata using only the held-out test split."""
    if samples < 0:
        raise ValueError("solver_samples must be nonnegative")
    rng = np.random.default_rng(seed)
    indices = data["test"]
    labels = data["distances"][indices]
    strata = [rng.permutation(indices[labels == depth]).tolist() for depth in np.unique(labels)]
    selected = []
    while len(selected) < min(samples, len(indices)):
        for group in strata:
            if group and len(selected) < samples:
                selected.append(int(group.pop()))
    return selected


def solver_evaluation(data, indices, heuristic, name, max_expansions, max_seconds) -> dict:
    rows = []
    for index in indices:
        result = solve(data["states"][index], heuristic, name, max_expansions, max_seconds)
        rows.append({"state_index": index, "initial_state": data["states"][index].tolist(),
                     "exact_distance": int(data["distances"][index]), **result.to_dict()})
    return {"samples": len(rows), "solved": sum(row["solved"] for row in rows),
            "success_rate": sum(row["solved"] for row in rows) / len(rows) if rows else None,
            "mean_expanded": float(np.mean([row["expanded"] for row in rows])) if rows else None,
            "mean_seconds": float(np.mean([row["seconds"] for row in rows])) if rows else None,
            "mean_solution_length": (float(np.mean([len(row["moves"]) for row in rows if row["solved"]]))
                                     if any(row["solved"] for row in rows) else None),
            "results": rows}


def _write_config(path: Path, config: dict) -> None:
    lines = []
    for section, values in config.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            # JSON strings, numbers, booleans and flat numeric arrays are also TOML literals.
            lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def aggregate(rows: list[dict]) -> dict:
    result = {}
    for variant in ("real", "frozen", "rewired", "mlp"):
        group = [row for row in rows if row["variant"] == variant]
        if not group:
            continue
        metrics = {}
        for field in ("mae", "rmse", "macro_depth_mae"):
            values = [row["evaluation"][field] for row in group]
            metrics[field] = {"mean": float(np.mean(values)),
                              "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
        rates = [row["solver"]["success_rate"] for row in group if row["solver"]["samples"]]
        metrics["solver_success_rate"] = {"mean": float(np.mean(rates)),
                                            "std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0} if rates else None
        result[variant] = {"seeds": [row["seed"] for row in group],
                           "trainable_parameters": group[0]["trainable_parameters"], **metrics}
    return result


def _report(path: Path, result: dict) -> None:
    plan = result["protocol"]
    lines = ["# MaleCNS 对照实验", "", f"完成状态：{'全部完成' if result['complete'] else '运行中'}。",
             f"训练数据：精确面转动距离 0～{plan['max_exact_depth']}，{plan['dataset_states']} 个状态。",
             f"种子：{plan['seeds']}；每组 {plan['epochs']} epoch；batch={plan['batch_size']}。",
             f"每个模型使用相同的 {len(plan['solver_indices'])} 个测试状态，搜索预算为 "
             f"{plan['max_expansions']} 次扩展 / {plan['max_seconds']} 秒。", "",
             "| 模型 | 可训练参数 | 测试 MAE（均值 ± 样本标准差） | 逐深度平均 MAE | 搜索复原率 |",
             "|---|---:|---:|---:|---:|"]
    for name, values in result["aggregate"].items():
        mae, macro = values["mae"], values["macro_depth_mae"]
        rate = values["solver_success_rate"]
        rate_text = f"{rate['mean']:.1%} ± {rate['std']:.1%}" if rate else "未测"
        lines.append(f"| {name} | {values['trainable_parameters']} | {mae['mean']:.4f} ± {mae['std']:.4f} "
                     f"| {macro['mean']:.4f} ± {macro['std']:.4f} | {rate_text} |")
    zero = result.get("uniform_cost")
    if zero and zero["samples"]:
        lines.extend(["", f"零启发式搜索：{zero['solved']}/{zero['samples']} 复原，"
                      f"平均扩展 {zero['mean_expanded']:.1f} 个状态。"])
    lines.extend(["", "## 单次运行", "", "| 模型 | 种子 | 测试 MAE | 复原数 | 训练秒数 | 检查点 |",
                  "|---|---:|---:|---:|---:|---|"])
    for row in result["runs"]:
        run = f"{row['variant']}-seed{row['seed']}"
        lines.append(f"| {row['variant']} | {row['seed']} | {row['evaluation']['mae']:.4f} | "
                     f"{row['solver']['solved']}/{row['solver']['samples']} | {row['training']['seconds']:.1f} "
                     f"| [{run}]({run}/best.pt) |")
    lines.extend(["", "## 解释范围", "",
                  "真实图、冻结图、重连图使用同一组输入/输出神经元。冻结图只训练适配层。",
                  "重连保持节点、符号、入出度、边数及每个源节点的接触总量；目标节点加权输入量会改变。",
                  "MLP 的参数量取最接近可训练图的整数隐藏宽度；优化次数相同，实际计算耗时不同。",
                  "固定一次数据划分，跨种子的标准差描述训练随机性；同一批测试状态重复使用，不是额外独立样本。",
                  "模型按验证 MAE 选检查点，测试集只用于报告。失败状态、动作、扩展数和原因保存在 evaluation.json。",
                  "本实验是浅层精确距离监督学习加有预算搜索，结果不能推断充分打乱魔方的复原能力。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(graph_path, dataset_path, output, seeds=(42, 43, 44), epochs=12,
                  batch_size=256, internal_steps=8, ports=16, device="auto",
                  solver_samples=12, max_expansions=5000, max_seconds=3.0) -> dict:
    if (not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds)
            or epochs < 1 or batch_size < 1 or internal_steps < 2 or ports < 1
            or max_expansions < 1 or not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("Need unique valid seeds, positive training/search budgets and >=2 internal steps")
    graph, data = ConnectomeGraph.load(graph_path), load_dataset(dataset_path)
    inputs, outputs = select_ports(graph, ports)
    audit = inspect_graph(graph, internal_steps, ports)
    if audit["outputs_receiving_input_within_updates"] < len(outputs):
        raise ValueError("Some selected outputs cannot receive input in time; inspect the graph or increase internal_steps")
    n, p = len(graph.node_ids), len(inputs)
    parameter_target = 326 * p + 1 + len(graph.sources) + 2 * n
    width = min(range(1, 1025), key=lambda h: abs(h * h + 327 * h + 1 - parameter_target))
    indices = select_solver_states(data, solver_samples)
    plan = {"format_version": 1, "graph_sha256": graph.fingerprint(),
            "dataset_sha256": data["metadata"]["sha256"],
            "dataset_split_sha256": data["metadata"]["split_sha256"],
            "max_exact_depth": data["metadata"]["max_exact_depth"], "dataset_states": len(data["states"]),
            "seeds": list(seeds), "epochs": epochs, "batch_size": batch_size,
            "internal_steps": internal_steps, "ports": p, "device": device,
            "learning_rate": 0.001, "balance_depth": True, "mlp_hidden_size": width,
            "input_body_ids": graph.node_ids[inputs].tolist(), "output_body_ids": graph.node_ids[outputs].tolist(),
            "solver_indices": indices, "max_expansions": max_expansions, "max_seconds": max_seconds,
            "rewire_seed_offset": 10000, "swaps_per_edge": 5}
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing benchmark protocol differs; choose a new --output directory")
    else:
        if any(root.iterdir()):
            raise ValueError("Benchmark output must be empty or contain a matching protocol")
        _save_json(protocol_path, plan)
    result = {"protocol": plan, "graph_source": graph.metadata["source"], "connectivity": audit,
              "runs": [], "aggregate": {}, "complete": False,
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    zero_path = root / "uniform-cost.json"
    if zero_path.exists():
        result["uniform_cost"] = json.loads(zero_path.read_text(encoding="utf-8"))
    else:
        result["uniform_cost"] = solver_evaluation(data, indices, None, "zero (uniform-cost)", max_expansions, max_seconds)
        _save_json(zero_path, result["uniform_cost"])
    for seed in seeds:
        control_path = root / f"rewired-seed{seed}.npz"
        if not control_path.exists():
            rewire_graph(graph, (seed + 10000) % 2**32).save(control_path)
        for variant in ("real", "frozen", "rewired", "mlp"):
            run = root / f"{variant}-seed{seed}"
            run.mkdir(exist_ok=True)
            model_config = {"kind": "mlp", "hidden_size": width} if variant == "mlp" else {
                "kind": "connectome", "graph": str(control_path if variant == "rewired" else Path(graph_path).resolve()),
                "internal_steps": internal_steps, "ports": p, "freeze_recurrent": variant == "frozen",
                "input_body_ids": plan["input_body_ids"], "output_body_ids": plan["output_body_ids"]}
            config = {"data": {"dataset": str(Path(dataset_path).resolve())}, "model": model_config,
                      "training": {"seed": seed, "device": device, "cpu_threads": 4, "epochs": epochs,
                                   "batch_size": batch_size, "learning_rate": 0.001, "balance_depth": True,
                                   "output": str(run)}}
            config_path = run / "config.toml"
            _write_config(config_path, config)
            training_path = run / "summary.json"
            if training_path.exists():
                training = json.loads(training_path.read_text(encoding="utf-8"))
                recorded = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
                if recorded["config"] != config:
                    raise ValueError(f"Completed run config differs at {run}")
            else:
                training = train(config_path)
            evaluation_path = run / "evaluation.json"
            if evaluation_path.exists():
                row = json.loads(evaluation_path.read_text(encoding="utf-8"))
            else:
                model, inference_device, checkpoint = load_checkpoint(run / "best.pt", device)
                if (checkpoint["dataset_sha256"] != plan["dataset_sha256"]
                        or checkpoint["dataset_split_sha256"] != plan["dataset_split_sha256"]):
                    raise ValueError("Benchmark checkpoint has a different dataset or split")
                evaluation = distance_metrics(model, data, "test", inference_device)
                evaluation["macro_depth_mae"] = float(np.mean(list(evaluation["per_depth_mae"].values())))
                states = data["states"][data["test"][:256]]
                predict(model, states, inference_device)  # warmup, including CUDA synchronization
                start = time.perf_counter()
                for _ in range(5):
                    predict(model, states, inference_device)
                latency = (time.perf_counter() - start) / 5
                solver = solver_evaluation(data, indices,
                                           lambda batch: predict(model, batch, inference_device),
                                           training["graph_source"], max_expansions, max_seconds)
                row = {"variant": variant, "seed": seed, "checkpoint": str(run / "best.pt"),
                       "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "training": training, "evaluation": evaluation, "solver": solver,
                       "prediction_batch_states": len(states), "prediction_batch_seconds": latency}
                _save_json(evaluation_path, row)
            result["runs"].append(row)
            result["aggregate"] = aggregate(result["runs"])
            _save_json(root / "comparison.json", result)
            _report(root / "REPORT.md", result)
            print(json.dumps({"event": "benchmark_run", "variant": variant, "seed": seed,
                              "mae": row["evaluation"]["mae"], "solved": row["solver"]["solved"]}), flush=True)
    result["complete"] = True
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _save_json(root / "comparison.json", result)
    _report(root / "REPORT.md", result)
    return {"output": str(root), "report": str(root / "REPORT.md"), "aggregate": result["aggregate"],
            "uniform_cost": {key: value for key, value in result["uniform_cost"].items() if key != "results"}}
