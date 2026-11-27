"""Export a self-contained cube player using the training state's geometry."""
from __future__ import annotations

import json
from pathlib import Path

from .cube import BASIS, FACES, MOVES, PERMUTATIONS, SOLVED, apply_moves, is_solved, parse_moves


_BOOTSTRAP_MARKER = "__CUBE_BOOTSTRAP__"


def _script_json(payload: dict) -> str:
    """Keep JSON safe inside a script element, including untrusted provenance."""
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for character, escaped in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                               ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        serialized = serialized.replace(character, escaped)
    return serialized


def render_visualization(scramble: str = "", moves: str = "",
                         metadata: dict | None = None, service: bool = False) -> str:
    """Render the same cube for offline replay or the local inference app."""
    scramble_moves, replay_moves = parse_moves(scramble), parse_moves(moves)
    details = dict(metadata or {"source": "manual/demo", "label": "手动动作演示"})
    details["solved"] = is_solved(apply_moves(apply_moves(SOLVED, scramble_moves), replay_moves))
    payload = {
        "faces": list(FACES), "allowedMoves": list(MOVES),
        "basis": BASIS, "permutations": PERMUTATIONS.tolist(), "solved": SOLVED.tolist(),
        "service": bool(service),
        "episode": {"scramble": scramble_moves, "moves": replay_moves, "metadata": details},
    }
    template = Path(__file__).with_name("visualizer.html").read_text(encoding="utf-8")
    if template.count(_BOOTSTRAP_MARKER) != 1:
        raise ValueError("Visualization template must contain exactly one bootstrap marker")
    return template.replace(_BOOTSTRAP_MARKER, _script_json(payload))


def render_embodied_visualization(scramble: str = "", moves: str = "",
                                  metadata: dict | None = None, service: bool = False,
                                  anatomy: dict | None = None,
                                  neural_trace: dict | None = None) -> str:
    """Render the dark dual-pane 3D Drosophila + MaleCNS neural firing stage."""
    scramble_moves, replay_moves = parse_moves(scramble), parse_moves(moves)
    details = dict(metadata or {"source": "manual/demo", "label": "手动动作演示"})
    details["solved"] = is_solved(apply_moves(apply_moves(SOLVED, scramble_moves), replay_moves))
    payload = {
        "faces": list(FACES), "allowedMoves": list(MOVES),
        "basis": BASIS, "permutations": PERMUTATIONS.tolist(), "solved": SOLVED.tolist(),
        "service": bool(service),
        "episode": {"scramble": scramble_moves, "moves": replay_moves, "metadata": details},
    }
    if anatomy is not None:
        payload["anatomy"] = anatomy
    if neural_trace is not None:
        payload["neuralTrace"] = neural_trace
    template = Path(__file__).with_name("embodied.html").read_text(encoding="utf-8")
    if template.count(_BOOTSTRAP_MARKER) != 1:
        raise ValueError("Visualization template must contain exactly one bootstrap marker")
    return template.replace(_BOOTSTRAP_MARKER, _script_json(payload))


def build_visualization(scramble: str = "", moves: str = "",
                        output: str | Path = "runs/cube-visualizer.html",
                        checkpoint: str | Path | None = None, device: str = "auto",
                        max_expansions: int = 20_000, max_seconds: float = 30.0,
                        heuristic_weight: float = 1.0, expansion_batch_size: int = 1,
                        search_strategy: str = "forward",
                        style: str = "classic") -> dict:
    """Export manual moves or a verified checkpoint-guided solution for replay.

    The browser starts from ``solved`` and applies ``episode.scramble`` before
    replaying ``episode.moves``. No network or browser process is required.
    """
    if search_strategy not in ("forward", "bidirectional"):
        raise ValueError("search_strategy must be forward or bidirectional")
    if style not in ("classic", "embodied"):
        raise ValueError("style must be classic or embodied")
    scramble_moves, replay_moves = parse_moves(scramble), parse_moves(moves)
    if checkpoint is not None and replay_moves:
        raise ValueError("Choose either explicit moves or a checkpoint-generated replay")

    template_name = "embodied.html" if style == "embodied" else "visualizer.html"
    template_path = Path(__file__).with_name(template_name).resolve()
    output_path = Path(output).expanduser().resolve()
    if output_path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Visualization output must be an .html or .htm file")
    if output_path == template_path:
        raise ValueError("Visualization output must not overwrite the source template")
    if checkpoint is not None and output_path == Path(checkpoint).expanduser().resolve():
        raise ValueError("Visualization output must not overwrite the checkpoint")
    template = template_path.read_text(encoding="utf-8")
    if template.count(_BOOTSTRAP_MARKER) != 1:
        raise ValueError("Visualization template must contain exactly one bootstrap marker")

    state = apply_moves(SOLVED, scramble_moves)
    metadata = {"source": "manual/demo", "label": "手动动作演示"}
    if checkpoint is not None:
        # Ordinary interactive exports do not import or initialize PyTorch.
        from .bidirectional_search import solve as bidirectional_solve
        from .search import solve
        from .train import load_checkpoint, predict

        model, inference_device, saved = load_checkpoint(checkpoint, device)
        graph = saved.get("graph")
        source = graph["metadata"]["source"] if graph is not None else "MLP baseline"
        solver = bidirectional_solve if search_strategy == "bidirectional" else solve
        extra = {}
        if heuristic_weight != 1.0:
            extra["heuristic_weight"] = heuristic_weight
        if expansion_batch_size != 1:
            extra["expansion_batch_size"] = expansion_batch_size
        result = solver(state, heuristic=lambda batch: predict(model, batch, inference_device),
                        heuristic_name=source, max_expansions=max_expansions,
                        max_seconds=max_seconds, **extra)
        if not result.solved:
            raise ValueError(f"Checkpoint-guided search failed: {result.reason}")
        replay_moves = parse_moves(" ".join(result.moves))
        if not is_solved(apply_moves(state, replay_moves)):
            raise ValueError("Checkpoint-guided search returned an invalid solution")
        search_meta = result.to_dict()
        if search_strategy != "forward":
            search_meta["search_strategy"] = search_strategy
        metadata = {"source": source, "label": "模型估值 + 搜索回放",
                    "checkpoint": str(Path(checkpoint).expanduser().resolve()),
                    "device": str(inference_device), "search": search_meta}
        if style == "embodied":
            import numpy as np
            from .anatomy import build_model_anatomy, compute_neural_trace
            from .cube import apply_move

            anat_cache = build_model_anatomy(graph, model)
            seq_states = [state]
            cur = state
            for mv in replay_moves[:96]:
                cur = apply_move(cur, mv)
                seq_states.append(cur)
            embedded_anatomy = anat_cache["public"]
            embedded_trace = compute_neural_trace(model, inference_device, anat_cache, np.stack(seq_states, axis=0))
        else:
            embedded_anatomy = None
            embedded_trace = None
    else:
        if style == "embodied":
            from .anatomy import build_model_anatomy
            embedded_anatomy = build_model_anatomy(None, None)["public"]
        else:
            embedded_anatomy = None
        embedded_trace = None
    metadata["solved"] = bool(is_solved(apply_moves(state, replay_moves)))

    payload = {
        "faces": list(FACES), "allowedMoves": list(MOVES),
        "basis": BASIS, "permutations": PERMUTATIONS.tolist(),
        "solved": SOLVED.tolist(),
        "episode": {"scramble": scramble_moves, "moves": replay_moves,
                    "metadata": metadata},
    }
    if embedded_anatomy is not None:
        payload["anatomy"] = embedded_anatomy
    if embedded_trace is not None:
        payload["neuralTrace"] = embedded_trace
    html = template.replace(_BOOTSTRAP_MARKER, _script_json(payload))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return {"output": str(output_path), "url": output_path.as_uri(),
            "source": metadata["source"], "scramble": scramble_moves, "moves": replay_moves}
