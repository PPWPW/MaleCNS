"""Compact 3D MaleCNS anatomy point cloud and real-time neural activity tracing."""
from __future__ import annotations

import base64
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch


ANATOMY_ASSET_PATH = Path(__file__).with_name("malecns_anatomy.npz")
_COORD_SCALE = 32500.0

# Palette group IDs for background CNS anatomy rendering:
# 0: Optic Lobe cyan-blue (ACh / general)
# 1: Optic Lobe amber-cyan (inhibitory / deep medulla-lobula)
# 2: Visual Projection / Centrifugal bright ice-cyan
# 3: Central Brain dorsal/excitatory warm gold-amber
# 4: Central Brain inhibitory sapphire-blue
# 5: Descending / Central Motor warm amber-orange
# 6: VNC intrinsic / Ascending turquoise-cyan
# 7: VNC inhibitory / Motor warm coral-amber
GROUP_NAMES = (
    "optic_lobe_ach",
    "optic_lobe_inh",
    "visual_projection",
    "central_brain_ach",
    "central_brain_inh",
    "descending_premotor",
    "vnc_ach",
    "vnc_motor_inh",
)


def _normalize_cns_coords(raw_xyz: np.ndarray, is_vnc: np.ndarray) -> np.ndarray:
    """Map raw MaleCNS EM coordinates into unified [-1, 1]^3 anterior-dorsal display space.

    In raw MaleCNS v1.0 coordinates, the Brain+OpticLobes occupy Z ~ [10k, 45k] and
    the VNC occupies Z ~ [64k, 135k] across a cervical connective gap with a posterior
    Y offset. Docking the VNC smoothly across the neck preserves exact local 3D soma
    geometry while matching the standard unified CNS atlas silhouette.
    """
    xyz = raw_xyz.astype(np.float64, copy=True)
    x = xyz[:, 0].copy()
    y = xyz[:, 1].copy()
    z = xyz[:, 2].copy()

    vnc_mask = is_vnc | (z > 52000.0)
    if np.any(vnc_mask):
        x[vnc_mask] = (x[vnc_mask] - 50050.0) * 1.24 + 48250.0
        y[vnc_mask] = (y[vnc_mask] - 56800.0) * 0.92 + 33200.0
        z[vnc_mask] = 39200.0 + (z[vnc_mask] - 63500.0) * 0.54

    # Display axes:
    # +X: right-to-left across optic lobes
    # +Y: ventral-to-dorsal (top of central brain is +Y, bottom of VNC is -Y)
    # +Z: posterior-to-anterior depth (camera faces anterior side)
    nx = (x - 48250.0) / 43500.0
    ny = (44800.0 - z) / 36500.0
    nz = (31500.0 - y) / 36500.0
    stacked = np.stack([nx, ny, nz], axis=1)
    return np.clip(stacked, -0.999, 0.999)


def _quantize_xyz(norm_xyz: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(norm_xyz * _COORD_SCALE), -32500, 32500).astype(np.int16)


def _classify_group(superclass: str | None, nt: str | None, raw_z: float) -> int:
    sc = (superclass or "").strip().lower()
    nt_key = (nt or "").strip().lower()
    inhibitory = nt_key in ("gaba", "glutamate", "glu", "histamine", "his")
    if sc.startswith("vnc") or sc in ("ascending_neuron", "efferent_ascending") or raw_z > 52000.0:
        if sc in ("vnc_motor", "vnc_efferent", "vnc_endocrine") or inhibitory:
            return 7
        return 6
    if sc in ("ol_intrinsic", "ol_sensory"):
        return 1 if inhibitory else 0
    if sc in ("visual_projection", "visual_centrifugal", "visual_projection_tbc"):
        return 2
    if sc in ("descending_neuron", "cb_motor", "efferent_descending", "cb_efferent"):
        return 5
    return 4 if inhibitory else 3


def build_anatomy_asset(
    annotations_path: str | Path = "data/raw/body-annotations-male-cns-v1.0-minconf-0.5.feather",
    neurotransmitters_path: str | Path = "data/raw/body-neurotransmitters-male-cns-v1.0.feather",
    xl_graph_path: str | Path = "data/processed/malecns-4096.npz",
    output_path: str | Path = ANATOMY_ASSET_PATH,
    background_samples: int = 145000,
    seed: int = 42,
) -> dict:
    """Extract compact 3D CNS background cloud + exact 4,096 model neuron coordinates."""
    import pyarrow.feather as feather
    from .graph import ConnectomeGraph

    ann = feather.read_table(
        annotations_path,
        columns=["bodyId", "status", "superclass", "type", "flywireType", "somaSide", "somaLocation", "tosomaLocation"],
    )
    nt_table = feather.read_table(neurotransmitters_path, columns=["body", "consensus_nt"])
    nt_by_id: dict[int, str] = {}
    for body, name in zip(nt_table["body"].to_pylist(), nt_table["consensus_nt"].to_pylist()):
        if body is not None and name is not None:
            nt_by_id[int(body)] = str(name)

    graph = ConnectomeGraph.load(xl_graph_path)
    model_ids = graph.node_ids.astype(np.int64)
    model_id_set = {int(v) for v in model_ids}

    ann_by_id: dict[int, dict] = {}
    bg_raw_xyz = []
    bg_is_vnc = []
    bg_groups = []

    for row in ann.to_pylist():
        bid = int(row["bodyId"])
        if bid in model_id_set:
            ann_by_id[bid] = row
        if row["status"] != "Traced":
            continue
        loc = row["somaLocation"] if row["somaLocation"] is not None else row["tosomaLocation"]
        if loc is None or len(loc) != 3:
            continue
        sc = row["superclass"]
        nt_name = nt_by_id.get(bid)
        bg_raw_xyz.append(loc)
        bg_is_vnc.append(str(sc or "").startswith("vnc") or sc == "ascending_neuron")
        bg_groups.append(_classify_group(sc, nt_name, float(loc[2])))

    bg_raw_arr = np.asarray(bg_raw_xyz, dtype=np.float64)
    bg_vnc_arr = np.asarray(bg_is_vnc, dtype=bool)
    bg_group_arr = np.asarray(bg_groups, dtype=np.uint8)

    rng = np.random.default_rng(seed)
    if len(bg_raw_arr) <= background_samples:
        chosen = np.arange(len(bg_raw_arr))
    else:
        selected_indices = []
        quotas = {
            0: int(background_samples * 0.30),
            1: int(background_samples * 0.13),
            2: int(background_samples * 0.09),
            3: int(background_samples * 0.14),
            4: int(background_samples * 0.08),
            5: int(background_samples * 0.04),
            6: int(background_samples * 0.14),
            7: int(background_samples * 0.08),
        }
        for gid, quota in quotas.items():
            candidates = np.flatnonzero(bg_group_arr == gid)
            if len(candidates) <= quota:
                selected_indices.append(candidates)
            else:
                selected_indices.append(np.sort(rng.choice(candidates, size=quota, replace=False)))
        chosen = np.concatenate(selected_indices)
    rng.shuffle(chosen)

    bg_norm = _normalize_cns_coords(bg_raw_arr[chosen], bg_vnc_arr[chosen])
    bg_xyz_q = _quantize_xyz(bg_norm)
    bg_group_q = bg_group_arr[chosen]

    # Exact 3D coordinates for all 4,096 model neurons
    model_raw = np.zeros((len(model_ids), 3), dtype=np.float64)
    has_coord = np.zeros(len(model_ids), dtype=bool)
    model_labels: list[str] = []
    for idx, bid in enumerate(model_ids):
        info = ann_by_id.get(int(bid), {})
        loc = info.get("somaLocation") or info.get("tosomaLocation")
        if loc is not None and len(loc) == 3:
            model_raw[idx] = loc
            has_coord[idx] = True
        cell_type = info.get("type") or info.get("flywireType") or f"CB#{bid}"
        side = info.get("somaSide")
        label = f"{cell_type}_{side}" if side in ("L", "R") and not str(cell_type).endswith(f"_{side}") else str(cell_type)
        model_labels.append(label)

    # Interpolate any missing soma coordinates from weighted synaptic neighbors
    for idx in np.flatnonzero(~has_coord):
        out_mask = (graph.sources == idx) & has_coord[graph.targets]
        in_mask = (graph.targets == idx) & has_coord[graph.sources]
        nbrs = np.concatenate([graph.targets[out_mask], graph.sources[in_mask]])
        weights = np.concatenate([graph.counts[out_mask], graph.counts[in_mask]])
        if len(nbrs):
            model_raw[idx] = np.average(model_raw[nbrs], axis=0, weights=weights)
        else:
            model_raw[idx] = [48250.0, 22000.0, 27000.0]

    model_norm = _normalize_cns_coords(model_raw, np.zeros(len(model_ids), dtype=bool))
    model_xyz_q = _quantize_xyz(model_norm)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        coord_scale=np.float32(_COORD_SCALE),
        bg_xyz=bg_xyz_q,
        bg_group=bg_group_q,
        model_body_ids=model_ids,
        model_xyz=model_xyz_q,
        model_signs=graph.signs.astype(np.int8),
        model_labels=json.dumps(model_labels, ensure_ascii=False, separators=(",", ":")),
    )
    return {
        "output": str(output.resolve()),
        "bytes": output.stat().st_size,
        "background_points": int(len(bg_xyz_q)),
        "model_neurons": int(len(model_ids)),
        "interpolated_neurons": int((~has_coord).sum()),
    }


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


@lru_cache(maxsize=1)
def _load_cached_asset() -> dict | None:
    if not ANATOMY_ASSET_PATH.exists():
        return None
    with np.load(ANATOMY_ASSET_PATH, allow_pickle=False) as data:
        body_ids = data["model_body_ids"].copy()
        xyz = data["model_xyz"].copy()
        signs = data["model_signs"].copy()
        labels = json.loads(str(data["model_labels"]))
        lookup = {int(bid): i for i, bid in enumerate(body_ids)}
        return {
            "coord_scale": float(data["coord_scale"]),
            "bg_xyz": data["bg_xyz"].copy(),
            "bg_group": data["bg_group"].copy(),
            "model_xyz": xyz,
            "model_signs": signs,
            "model_labels": labels,
            "lookup": lookup,
        }


def _synthetic_fallback_anatomy(node_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Deterministic fallback when running unit-test fixtures without real body IDs."""
    rng = np.random.default_rng(1042)
    angles = np.linspace(0.0, 2.0 * np.pi, max(node_count, 4), endpoint=False)[:node_count]
    radii = 0.25 + 0.22 * np.sin(angles * 3.0 + 0.4)
    nx = np.cos(angles) * radii * 1.25
    ny = 0.35 + np.sin(angles) * radii * 0.75
    nz = 0.18 * np.sin(angles * 2.0)
    node_xyz = _quantize_xyz(np.stack([nx, ny, nz], axis=1))

    bg_n = 1200
    t = rng.uniform(0.0, 2.0 * np.pi, bg_n)
    u = rng.normal(0.0, 1.0, (bg_n, 3))
    bg_x = np.concatenate([
        -0.62 + 0.24 * np.cos(t[:400]),
        0.62 + 0.24 * np.cos(t[400:800]),
        0.26 * u[800:1050, 0],
        0.18 * u[1050:, 0],
    ])
    bg_y = np.concatenate([
        0.32 + 0.28 * np.sin(t[:400]),
        0.32 + 0.28 * np.sin(t[400:800]),
        0.46 + 0.18 * u[800:1050, 1],
        -0.38 + 0.24 * u[1050:, 1],
    ])
    bg_z = 0.16 * np.clip(u[:, 2], -2.0, 2.0)
    bg_xyz = _quantize_xyz(np.clip(np.stack([bg_x, bg_y, bg_z], axis=1), -0.98, 0.98))
    bg_group = np.zeros(bg_n, dtype=np.uint8)
    bg_group[400:800] = 0
    bg_group[800:1050] = 3
    bg_group[1050:] = 6
    labels = [f"N#{i}" for i in range(node_count)]
    return bg_xyz, bg_group, node_xyz, labels


def build_model_anatomy(saved_graph: dict | None, model) -> dict:
    """Prepare serialized anatomy payload and cached graph indexing for a loaded checkpoint."""
    asset = _load_cached_asset()
    raw_ids = saved_graph.get("node_ids") if isinstance(saved_graph, dict) else None
    node_ids = np.asarray(raw_ids if raw_ids is not None else np.arange(4), dtype=np.int64)
    n = len(node_ids)

    raw_signs = saved_graph.get("signs") if isinstance(saved_graph, dict) else None
    if raw_signs is not None and len(raw_signs) == n:
        signs = np.asarray(raw_signs, dtype=np.int8)
    else:
        signs = np.ones(n, dtype=np.int8)

    if asset is not None:
        bg_xyz = asset["bg_xyz"]
        bg_group = asset["bg_group"]
        coord_scale = asset["coord_scale"]
        lookup = asset["lookup"]
        node_xyz = np.zeros((n, 3), dtype=np.int16)
        labels: list[str] = []
        matched = 0
        rng = np.random.default_rng(77)
        for i, bid in enumerate(node_ids):
            mapped = lookup.get(int(bid))
            if mapped is not None:
                node_xyz[i] = asset["model_xyz"][mapped]
                labels.append(asset["model_labels"][mapped])
                if raw_signs is None:
                    signs[i] = asset["model_signs"][mapped]
                matched += 1
            else:
                angle = 2.0 * np.pi * (i / max(n, 1))
                pos = np.array([[0.32 * np.cos(angle), 0.42 + 0.22 * np.sin(angle), 0.14 * rng.normal()]])
                node_xyz[i] = _quantize_xyz(pos)[0]
                labels.append(f"CB#{int(bid)}")
    else:
        coord_scale = _COORD_SCALE
        bg_xyz, bg_group, node_xyz, labels = _synthetic_fallback_anatomy(n)
        matched = 0

    roles = np.zeros(n, dtype=np.uint8)  # 0: recurrent, 1: input port, 2: output port
    in_nodes = getattr(model, "input_nodes", None)
    out_nodes = getattr(model, "output_nodes", None)
    if isinstance(in_nodes, torch.Tensor):
        valid_in = in_nodes.detach().cpu().numpy()
        valid_in = valid_in[(valid_in >= 0) & (valid_in < n)]
        roles[valid_in] = 1
    if isinstance(out_nodes, torch.Tensor):
        valid_out = out_nodes.detach().cpu().numpy()
        valid_out = valid_out[(valid_out >= 0) & (valid_out < n)]
        roles[valid_out] = 2

    # Extract top structural synapses for visual axonal pulse rendering
    sources = np.asarray(saved_graph.get("sources", []), dtype=np.int64) if isinstance(saved_graph, dict) else np.empty(0, dtype=np.int64)
    targets = np.asarray(saved_graph.get("targets", []), dtype=np.int64) if isinstance(saved_graph, dict) else np.empty(0, dtype=np.int64)
    counts = np.asarray(saved_graph.get("counts", []), dtype=np.float32) if isinstance(saved_graph, dict) else np.empty(0, dtype=np.float32)

    valid_edges = (
        (len(sources) == len(targets))
        and len(sources) > 0
        and np.all((sources >= 0) & (sources < n) & (targets >= 0) & (targets < n))
    )
    if valid_edges:
        if len(counts) != len(sources):
            counts = np.ones(len(sources), dtype=np.float32)
        if hasattr(model, "connection_weights"):
            with torch.no_grad():
                eff_weights = model.connection_weights().detach().cpu().abs().numpy().astype(np.float32)
        else:
            eff_weights = counts.astype(np.float32)
        top_edge_cap = min(2400, len(sources))
        top_order = np.argsort(-eff_weights)[:top_edge_cap]
        edge_src = sources[top_order].astype(np.uint16)
        edge_dst = targets[top_order].astype(np.uint16)
        edge_strength = eff_weights[top_order].astype(np.float32)
        edge_sign = signs[edge_src].astype(np.int8)
    else:
        edge_src = np.empty(0, dtype=np.uint16)
        edge_dst = np.empty(0, dtype=np.uint16)
        edge_strength = np.empty(0, dtype=np.float32)
        edge_sign = np.empty(0, dtype=np.int8)

    public_payload = {
        "coord_scale": coord_scale,
        "background_count": int(len(bg_xyz)),
        "bg_xyz_b64": _b64(bg_xyz),
        "bg_group_b64": _b64(bg_group),
        "node_count": int(n),
        "matched_real_coords": int(matched),
        "node_xyz_b64": _b64(node_xyz),
        "node_signs_b64": _b64(signs),
        "node_roles_b64": _b64(roles),
        "structural_edge_count": int(min(600, len(edge_src))),
        "structural_edges_b64": _b64(np.column_stack([edge_src[:600], edge_dst[:600]]).astype(np.uint16))
        if len(edge_src) else "",
    }
    return {
        "public": public_payload,
        "node_ids": node_ids,
        "labels": labels,
        "signs": signs,
        "roles": roles,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_strength": edge_strength,
        "edge_sign": edge_sign,
    }


@torch.no_grad()
def compute_neural_trace(
    model,
    device,
    anatomy_cache: dict,
    states: np.ndarray,
    top_neurons: int = 260,
    top_synapses: int = 80,
) -> dict:
    """Run real recurrent MaleCNS propagation across cube states and pack firing waves."""
    n = len(anatomy_cache["node_ids"])
    steps_count = len(states)
    if steps_count == 0:
        return {"steps": 0, "waves_per_step": 0, "top_k": 0, "values": [], "waves_idx_b64": "",
                "waves_amp_b64": "", "synapses": [], "highlights": []}

    model.eval()
    target_device = torch.device(device)
    if hasattr(model, "trace_states"):
        tensor = torch.as_tensor(states, dtype=torch.uint8, device=target_device)
        values_t, waves_t = model.trace_states(tensor)
        values = values_t.detach().cpu().numpy().astype(np.float32)
        # Stack shape: (steps_count, num_waves, n)
        waves = np.stack([w.detach().cpu().numpy().astype(np.float32) for w in waves_t], axis=1)
    else:
        # Lightweight deterministic fallback for mocked test models without recurrent dynamics
        internal = int(getattr(model, "internal_steps", 4))
        values = np.linspace(float(steps_count - 1), 0.0, steps_count, dtype=np.float32)
        waves = np.zeros((steps_count, internal + 1, n), dtype=np.float32)
        for s in range(steps_count):
            for w in range(internal + 1):
                idx = (s + w) % max(n, 1)
                waves[s, w, idx] = 1.5

    num_waves_raw = waves.shape[1]
    # Subsample up to 5 distinct propagation stages (Input -> Early/Mid/Late Recurrent -> Readout)
    # so large internal_steps (e.g. 12 in XL) stay compact and visually readable per cube turn.
    if num_waves_raw > 5:
        wave_indices = np.unique(np.rint(np.linspace(0, num_waves_raw - 1, 5)).astype(int))
        waves = waves[:, wave_indices, :]
    num_waves = waves.shape[1]
    k = min(top_neurons, n)

    roles = anatomy_cache["roles"]
    in_mask = roles == 1
    rec_mask = roles == 0
    out_mask = roles == 2

    # Compute state-transition phasic change normalized per functional population
    # so input drive does not mask downstream recurrent interneurons and readout ports.
    phasic = np.zeros_like(waves)
    phasic[0] = waves[0] * 0.7
    if steps_count > 1:
        phasic[1:] = np.abs(waves[1:] - waves[:-1]) * 2.6 + waves[1:] * 0.18

    norm_salience = np.zeros_like(phasic)
    for w in range(num_waves):
        prog = w / max(num_waves - 1, 1)  # 0.0 (input injection) -> 1.0 (value readout)
        role_weights = (
            (1.35 - 0.95 * prog, in_mask),
            (0.35 + 1.15 * np.sin(prog * np.pi), rec_mask),
            (0.20 + 1.25 * (prog ** 1.4), out_mask),
        )
        for s in range(steps_count):
            row = phasic[s, w]
            scaled = np.zeros_like(row)
            for weight, mask in role_weights:
                if np.any(mask):
                    sub = row[mask]
                    p98 = float(np.percentile(sub, 98)) if len(sub) > 4 else float(sub.max())
                    denom = max(p98, 1e-5)
                    scaled[mask] = (sub / denom) * weight
            norm_salience[s, w] = scaled

    idx_out = np.zeros((steps_count, num_waves, k), dtype=np.uint16)
    amp_out = np.zeros((steps_count, num_waves, k), dtype=np.uint8)

    edge_src = anatomy_cache["edge_src"]
    edge_dst = anatomy_cache["edge_dst"]
    edge_strength = anatomy_cache["edge_strength"]
    node_ids = anatomy_cache["node_ids"]
    labels = anatomy_cache["labels"]
    signs = anatomy_cache["signs"]
    role_names = ("recurrent", "input", "output")

    step_synapses: list[list[list[int]]] = []
    step_highlights: list[list[dict]] = []

    for s in range(steps_count):
        for w in range(num_waves):
            salience = norm_salience[s, w]
            if k == n:
                top_idx = np.argsort(-salience)
            else:
                part = np.argpartition(-salience, k - 1)[:k]
                top_idx = part[np.argsort(-salience[part])]
            vals = salience[top_idx]
            peak = float(vals[0]) if len(vals) and vals[0] > 1e-6 else 1.0
            norm_amp = np.clip(np.rint((vals / peak) * 255.0), 0, 255).astype(np.uint8)
            idx_out[s, w] = top_idx.astype(np.uint16)
            amp_out[s, w] = norm_amp

        # Active synaptic pulses across the recurrent steps of state s
        mean_rec = norm_salience[s, 1:].mean(axis=0) if num_waves > 1 else norm_salience[s, 0]
        raw_final = waves[s, -1]
        if len(edge_src):
            flux = edge_strength * mean_rec[edge_src] * (0.25 + mean_rec[edge_dst])
            syn_k = min(top_synapses, len(flux))
            if syn_k == len(flux):
                top_e = np.argsort(-flux)
            else:
                part_e = np.argpartition(-flux, syn_k - 1)[:syn_k]
                top_e = part_e[np.argsort(-flux[part_e])]
            e_peak = float(flux[top_e[0]]) if len(top_e) and flux[top_e[0]] > 1e-7 else 1.0
            syn_list = [
                [int(edge_src[e]), int(edge_dst[e]), int(np.clip(round(float(flux[e]) / e_peak * 255.0), 18, 255))]
                for e in top_e
                if flux[e] > 1e-7
            ]
        else:
            syn_list = []
        step_synapses.append(syn_list)

        # Balanced biological highlights across Input, Recurrent, and Output populations
        chosen_hl: list[int] = []
        for mask, quota in ((in_mask, 2), (rec_mask, 2), (out_mask, 2)):
            cand = np.flatnonzero(mask)
            if len(cand):
                best = cand[np.argsort(-mean_rec[cand])[:quota]]
                chosen_hl.extend(int(x) for x in best)
        if len(chosen_hl) < min(6, n):
            for idx in np.argsort(-mean_rec):
                if int(idx) not in chosen_hl:
                    chosen_hl.append(int(idx))
                if len(chosen_hl) >= min(6, n):
                    break
        step_highlights.append([
            {
                "node": idx,
                "body_id": int(node_ids[idx]),
                "label": labels[idx],
                "sign": "+" if int(signs[idx]) > 0 else "-",
                "nt": "ACh" if int(signs[idx]) > 0 else "GABA/Glu",
                "role": role_names[int(roles[idx])],
                "activity": round(float(raw_final[idx]), 3),
                "salience": round(float(mean_rec[idx]), 3),
            }
            for idx in chosen_hl
        ])

    active_counts = [
        int((waves[s, -1] > 0.05).sum()) for s in range(steps_count)
    ]

    return {
        "steps": int(steps_count),
        "waves_per_step": int(num_waves),
        "top_k": int(k),
        "values": [round(float(v), 4) for v in values],
        "active_counts": active_counts,
        "waves_idx_b64": _b64(idx_out),
        "waves_amp_b64": _b64(amp_out),
        "synapses": step_synapses,
        "highlights": step_highlights,
    }
