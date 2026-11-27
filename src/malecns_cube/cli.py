"""CLI; all demo graph provenance is visible in training and inference output."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import sys
import unittest


def emit(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=True), flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MaleCNS-constrained virtual cube experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Show Python, dependency and GPU status")
    commands.add_parser("test", help="Run environment, graph, gradient and search checks")

    app = commands.add_parser("app", help="Start the local interactive MaleCNS cube project")
    app.add_argument("--checkpoint")
    app.add_argument("--port", type=int, default=8765)
    app.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    app.add_argument("--view", choices=("classic", "embodied"), default="classic")
    app.add_argument("--no-open", action="store_true")

    exporter = commands.add_parser("export-model", help="Export portable real MaleCNS inference weights")
    exporter.add_argument("--checkpoint")
    exporter.add_argument("--output", default="models/malecns-cube.pt")
    exporter.add_argument("--force", action="store_true")

    expander = commands.add_parser("expand-model", help="Create an untrained, auditable warm start on a larger real MaleCNS graph")
    expander.add_argument("--checkpoint", required=True)
    expander.add_argument("--graph", required=True)
    expander.add_argument("--ports", type=int)
    expander.add_argument("--encoder-hidden", type=int)
    expander.add_argument("--readout-hidden", type=int)
    expander.add_argument("--new-edge-logscale", type=float, default=-2.0)
    expander.add_argument("--output", required=True)
    expander.add_argument("--force", action="store_true")

    dataset = commands.add_parser("build-dataset", help="Generate exact shallow BFS distances")
    dataset.add_argument("--depth", type=int, default=3)
    dataset.add_argument("--max-states", type=int, default=100000)
    dataset.add_argument("--seed", type=int, default=42)
    dataset.add_argument("--output", default="data/processed/shallow-depth3.npz")

    fixture = commands.add_parser("demo-graph", help="Generate a SYNTHETIC graph for pipeline checks")
    fixture.add_argument("--nodes", type=int, default=128)
    fixture.add_argument("--degree", type=int, default=6)
    fixture.add_argument("--seed", type=int, default=42)
    fixture.add_argument("--output", default="runs/demo/synthetic-128.npz")

    download = commands.add_parser("download-data", help="Explicitly download official MaleCNS files (~1.1 GB)")
    download.add_argument("--output", default="data/raw")
    download.add_argument("--metadata-only", action="store_true")

    importer = commands.add_parser("import-graph", help="Build a real induced MaleCNS subset from local files")
    importer.add_argument("--annotations", default="data/raw/body-annotations-male-cns-v1.0-minconf-0.5.feather")
    importer.add_argument("--neurotransmitters", default="data/raw/body-neurotransmitters-male-cns-v1.0.feather")
    importer.add_argument("--weights", default="data/raw/connectome-weights-male-cns-v1.0-minconf-0.5.feather")
    importer.add_argument("--output", default="data/processed/malecns-256.npz")
    importer.add_argument("--max-nodes", type=int, default=256)
    importer.add_argument("--min-synapses", type=int, default=1)
    importer.add_argument("--superclass", default="cb_intrinsic")

    rewiring = commands.add_parser("rewire-graph", help="Degree-preserving topology control")
    rewiring.add_argument("--graph", required=True)
    rewiring.add_argument("--output", required=True)
    rewiring.add_argument("--seed", type=int, default=43)
    rewiring.add_argument("--swaps-per-edge", type=int, default=5)

    inspector = commands.add_parser("inspect-graph", help="Audit SCCs and adapter paths within internal updates")
    inspector.add_argument("--graph", required=True)
    inspector.add_argument("--internal-steps", type=int, default=8)
    inspector.add_argument("--ports", type=int, default=16)
    inspector.add_argument("--output")

    benchmark = commands.add_parser("benchmark", help="Train and compare real, frozen, rewired and MLP controls")
    benchmark.add_argument("--graph", required=True)
    benchmark.add_argument("--dataset", default="data/processed/shallow-depth4.npz")
    benchmark.add_argument("--output", default="runs/real-benchmark")
    benchmark.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    benchmark.add_argument("--epochs", type=int, default=12)
    benchmark.add_argument("--batch-size", type=int, default=256)
    benchmark.add_argument("--internal-steps", type=int, default=8)
    benchmark.add_argument("--ports", type=int, default=16)
    benchmark.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    benchmark.add_argument("--solver-samples", type=int, default=12)
    benchmark.add_argument("--max-expansions", type=int, default=5000)
    benchmark.add_argument("--max-seconds", type=float, default=3)

    trainer = commands.add_parser("train", help="Fit a distance estimator from a TOML configuration")
    trainer.add_argument("--config", default="configs/connectome-large-supervised.toml")
    trainer.add_argument("--device", choices=("auto", "cpu", "cuda"))
    trainer.add_argument("--epochs", type=int)
    trainer.add_argument("--output")

    value_trainer = commands.add_parser("train-value", help="Warm-start/resume anchored Bellman value iteration")
    value_trainer.add_argument("--config", default="configs/connectome-value.toml")
    value_trainer.add_argument("--device", choices=("auto", "cpu", "cuda"))
    value_trainer.add_argument("--steps", type=int, help="Total update budget, including resumed updates")
    value_trainer.add_argument("--output")
    value_trainer.add_argument("--resume", help="Full last.pt from this output directory")

    evaluator = commands.add_parser("evaluate", help="Measure held-out errors and optionally solving performance")
    evaluator.add_argument("--checkpoint", required=True)
    evaluator.add_argument("--dataset", default="data/processed/shallow-depth5.npz")
    evaluator.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluator.add_argument("--split", choices=("val", "test"), default="test")
    evaluator.add_argument("--solver-samples", type=int, default=0)
    evaluator.add_argument("--max-expansions", type=int, default=5000)
    evaluator.add_argument("--max-seconds", type=float, default=5)
    evaluator.add_argument("--output")

    search_evaluator = commands.add_parser("evaluate-search", help="Reproducible independent deep-scramble acceptance of one model")
    search_evaluator.add_argument("--checkpoint", required=True)
    search_evaluator.add_argument("--search-strategy", choices=("forward", "bidirectional"), default="forward")
    search_evaluator.add_argument("--dataset", required=True)
    search_evaluator.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    search_evaluator.add_argument("--depths", type=int, nargs="+", default=[10, 12, 14])
    search_evaluator.add_argument("--samples-per-depth", type=int, default=2)
    search_evaluator.add_argument("--seed", type=int, default=4210)
    search_evaluator.add_argument("--max-seconds", "--seconds", type=float, default=15)
    search_evaluator.add_argument("--max-expansions", type=int, default=100000)
    search_evaluator.add_argument("--heuristic-weight", type=float, default=5.0)
    search_evaluator.add_argument("--expansion-batch-size", type=int, default=32)
    input_manifests = search_evaluator.add_mutually_exclusive_group()
    input_manifests.add_argument("--validation-manifest")
    input_manifests.add_argument("--xl-manifest", help="Use the frozen XL final suite and its fixed search budget")
    search_evaluator.add_argument("--output")

    xl_prepare = commands.add_parser("prepare-xl-suites", help="Freeze XL development and final holdouts without search")
    xl_prepare.add_argument("--output", default="runs/xl-development/manifest.json")

    xl_compare = commands.add_parser("compare-xl-checkpoints", help="Run or resume the paired XL development search")
    xl_compare.add_argument("--manifest", default="runs/xl-development/manifest.json")
    xl_compare.add_argument("--output", default="runs/xl-development/comparison.json")
    xl_compare.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    solver = commands.add_parser("solve", help="Solve a legal state generated by a move sequence")
    solver.add_argument("--scramble", default="R U F")
    solver.add_argument("--checkpoint")
    solver.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    solver.add_argument("--search-strategy", choices=("auto", "forward", "bidirectional"), default="auto")
    solver.add_argument("--max-expansions", type=int, default=20000)
    solver.add_argument("--max-seconds", type=float, default=30)
    solver.add_argument("--heuristic-weight", type=float)
    solver.add_argument("--expansion-batch-size", type=int)

    visualizer = commands.add_parser("visualize", help="Export and open an offline animated 3D cube player")
    visualizer.add_argument("--scramble", default="")
    visualizer.add_argument("--moves", default="")
    visualizer.add_argument("--output", default="runs/cube-visualizer.html")
    visualizer.add_argument("--checkpoint")
    visualizer.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    visualizer.add_argument("--search-strategy", choices=("auto", "forward", "bidirectional"), default="auto")
    visualizer.add_argument("--max-expansions", type=int, default=20000)
    visualizer.add_argument("--max-seconds", type=float, default=30)
    visualizer.add_argument("--heuristic-weight", type=float)
    visualizer.add_argument("--expansion-batch-size", type=int)
    visualizer.add_argument("--style", choices=("classic", "embodied"), default="classic")
    visualizer.add_argument("--no-open", action="store_true", help="Save the player without opening a browser")
    return parser


def run(args) -> None:
    if args.command == "app":
        from .app import serve_app
        from .project import resolve_checkpoint
        serve_app(resolve_checkpoint(args.checkpoint), args.device, args.port, not args.no_open, args.view)
    elif args.command == "export-model":
        from .project import export_model
        emit(export_model(args.checkpoint, args.output, args.force))
    elif args.command == "expand-model":
        from .expand_model import expand_model
        extra = (args.ports,) if args.ports is not None else ()
        emit(expand_model(args.checkpoint, args.graph, args.output, args.encoder_hidden,
                          args.readout_hidden, args.new_edge_logscale, args.force, *extra))
    elif args.command == "doctor":
        result = {"python": sys.executable, "python_version": platform.python_version(),
                  "dependencies": {name: importlib.util.find_spec(name) is not None
                                   for name in ("torch", "numpy", "pyarrow")}}
        if result["dependencies"]["torch"]:
            import torch
            result.update(torch=str(torch.__version__), cuda=torch.cuda.is_available())
            if torch.cuda.is_available():
                result.update(gpu=torch.cuda.get_device_name(0),
                              gpu_memory_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
        emit(result)
    elif args.command == "test":
        root = Path(__file__).resolve().parents[2]
        suite = unittest.defaultTestLoader.discover(str(root / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
    elif args.command == "build-dataset":
        from .dataset import build_dataset
        emit(build_dataset(args.output, args.depth, args.seed, args.max_states))
    elif args.command == "demo-graph":
        from .graph import synthetic_graph
        graph = synthetic_graph(args.nodes, args.degree, args.seed)
        graph.save(args.output)
        emit(graph.summary())
    elif args.command == "download-data":
        from .download import download_data
        emit(download_data(args.output, args.metadata_only))
    elif args.command == "import-graph":
        from .graph import import_malecns
        emit(import_malecns(args.annotations, args.neurotransmitters, args.weights,
                            args.output, args.max_nodes, args.min_synapses, args.superclass))
    elif args.command == "rewire-graph":
        from .graph import ConnectomeGraph
        from .controls import rewire_graph
        graph = rewire_graph(ConnectomeGraph.load(args.graph), args.seed, args.swaps_per_edge)
        graph.save(args.output)
        emit(graph.summary())
    elif args.command == "inspect-graph":
        from .graph import ConnectomeGraph
        from .diagnostics import inspect_graph
        result = inspect_graph(ConnectomeGraph.load(args.graph), args.internal_steps, args.ports)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        emit(result)
    elif args.command == "benchmark":
        from .benchmark import run_benchmark
        emit(run_benchmark(args.graph, args.dataset, args.output, args.seeds, args.epochs,
                           args.batch_size, args.internal_steps, args.ports, args.device,
                           args.solver_samples, args.max_expansions, args.max_seconds))
    elif args.command == "train":
        from .train import train
        emit(train(args.config, args.device, args.epochs, args.output))
    elif args.command == "train-value":
        from .value_iteration import train_value
        emit(train_value(args.config, args.device, args.steps, args.output, args.resume))
    elif args.command == "evaluate":
        from .train import evaluate
        result = evaluate(args.checkpoint, args.dataset, args.device, args.solver_samples,
                          args.max_expansions, args.max_seconds, args.split)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        emit(result)
    elif args.command == "evaluate-search":
        from .evaluate_search import evaluate_search
        xl_options = {"xl_manifest": args.xl_manifest} if args.xl_manifest is not None else {}
        emit(evaluate_search(args.checkpoint, args.dataset, args.device, args.depths,
                             args.samples_per_depth, args.seed, args.max_seconds,
                             args.max_expansions, args.heuristic_weight, args.expansion_batch_size,
                             args.validation_manifest, args.output, args.search_strategy, **xl_options))
    elif args.command == "prepare-xl-suites":
        from .xl_development import prepare_xl_suites
        emit(prepare_xl_suites(args.output))
    elif args.command == "compare-xl-checkpoints":
        from .xl_development import compare_xl_checkpoints
        emit(compare_xl_checkpoints(args.manifest, args.output, args.device))
    elif args.command == "visualize":
        from .visualize import build_visualization
        strategy = "forward" if args.search_strategy == "auto" else args.search_strategy
        weight = 1.0 if args.heuristic_weight is None else args.heuristic_weight
        batch_size = 1 if args.expansion_batch_size is None else args.expansion_batch_size
        if args.checkpoint and (args.search_strategy == "auto" or args.heuristic_weight is None
                                or args.expansion_batch_size is None):
            saved = __import__("torch").load(args.checkpoint, map_location="cpu", weights_only=True)
            nodes = len(saved["graph"]["node_ids"]) if saved.get("graph") else 0
            if args.search_strategy == "auto":
                strategy = "bidirectional" if nodes >= 4096 else "forward"
            if args.heuristic_weight is None:
                weight = 15.0 if nodes >= 4096 else 5.0 if nodes >= 1024 else 1.5 if nodes else 1.0
            if args.expansion_batch_size is None:
                batch_size = 128 if nodes >= 4096 else 32 if nodes >= 1024 else 1
        result = build_visualization(
            scramble=args.scramble, moves=args.moves, output=args.output,
            checkpoint=args.checkpoint, device=args.device,
            max_expansions=args.max_expansions, max_seconds=args.max_seconds,
            heuristic_weight=weight, expansion_batch_size=batch_size,
            search_strategy=strategy, style=args.style)
        if not args.no_open:
            import webbrowser
            try:
                opened = webbrowser.open(result["url"])
            except (webbrowser.Error, OSError):
                opened = False
            if not opened:
                print(f"Open the generated player in a browser: {result['output']}", file=sys.stderr)
        emit(result)
    elif args.command == "solve":
        from .bidirectional_search import solve as bidirectional_solve
        from .cube import SOLVED, apply_moves, render_net
        from .search import solve
        state = apply_moves(SOLVED, args.scramble)
        print(render_net(state), flush=True)
        heuristic, name = None, "zero (uniform-cost; no trained network)"
        nodes = 0
        if args.checkpoint:
            from .train import load_checkpoint, predict
            model, device, checkpoint = load_checkpoint(args.checkpoint, args.device)
            heuristic = lambda batch: predict(model, batch, device)
            name = checkpoint["graph"]["metadata"]["source"] if checkpoint["graph"] else "MLP baseline"
            nodes = len(checkpoint["graph"]["node_ids"]) if checkpoint.get("graph") else 0
        strategy = (("bidirectional" if nodes >= 4096 else "forward")
                    if args.search_strategy == "auto" else args.search_strategy)
        weight = ((15.0 if nodes >= 4096 else 5.0 if nodes >= 1024 else 1.5 if args.checkpoint else 1.0)
                  if args.heuristic_weight is None else args.heuristic_weight)
        batch_size = ((128 if nodes >= 4096 else 32 if nodes >= 1024 else 1)
                      if args.expansion_batch_size is None else args.expansion_batch_size)
        solver_fn = bidirectional_solve if strategy == "bidirectional" else solve
        result = solver_fn(state, heuristic, name, args.max_expansions,
                           args.max_seconds, weight, expansion_batch_size=batch_size)
        emit(result.to_dict())
        if not result.solved:
            raise SystemExit(1)


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError, ImportError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")
