"""Sparse directed graphs with provenance and explicit transmitter assumptions."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np


@dataclass
class ConnectomeGraph:
    node_ids: np.ndarray
    sources: np.ndarray
    targets: np.ndarray
    counts: np.ndarray
    signs: np.ndarray
    metadata: dict

    def validate(self) -> None:
        n, e = len(self.node_ids), len(self.sources)
        if n < 4 or e == 0:
            raise ValueError("Graph needs at least four nodes and one edge")
        if self.node_ids.ndim != 1 or len(np.unique(self.node_ids)) != n:
            raise ValueError("Node IDs must be unique and one-dimensional")
        if not (len(self.targets) == len(self.counts) == e) or len(self.signs) != n:
            raise ValueError("Graph array lengths disagree")
        if np.any(self.sources < 0) or np.any(self.targets < 0) or np.any(self.sources >= n) or np.any(self.targets >= n):
            raise ValueError("Edge index out of bounds")
        if not np.all(np.isfinite(self.counts)) or np.any(self.counts <= 0):
            raise ValueError("Contact counts must be finite and positive")
        if not np.all(np.isin(self.signs, [-1, 1])):
            raise ValueError("Model signs must be +1 or -1")
        if len(np.unique(np.stack([self.sources, self.targets], axis=1), axis=0)) != e:
            raise ValueError("Duplicate neuron pairs must be aggregated")

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for value in (self.node_ids, self.sources, self.targets, self.counts, self.signs):
            digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()

    def summary(self) -> dict:
        return {**self.metadata, "nodes": len(self.node_ids), "edges": len(self.sources),
                "contact_sum": float(self.counts.sum()), "sha256": self.fingerprint(),
                "inhibitory_nodes": int((self.signs < 0).sum())}

    def save(self, path: str | Path) -> None:
        self.validate()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, node_ids=self.node_ids, sources=self.sources,
                            targets=self.targets, counts=self.counts, signs=self.signs,
                            metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path: str | Path) -> "ConnectomeGraph":
        with np.load(path, allow_pickle=False) as data:
            graph = cls(*(data[name].copy() for name in
                          ("node_ids", "sources", "targets", "counts", "signs")),
                        json.loads(str(data["metadata"])))
        graph.validate()
        return graph


def synthetic_graph(nodes: int = 128, degree: int = 6, seed: int = 42) -> ConnectomeGraph:
    """Pipeline fixture: no connection here comes from MaleCNS."""
    if nodes < 4 or not 1 <= degree < nodes:
        raise ValueError("Need nodes >= 4 and 1 <= degree < nodes")
    rng = np.random.default_rng(seed)
    sources, targets = [], []
    for source in range(nodes):
        ring = (source + 1) % nodes
        pool = [target for target in range(nodes) if target not in (source, ring)]
        chosen = [ring] + rng.choice(pool, degree - 1, replace=False).tolist()
        sources.extend([source] * degree)
        targets.extend(chosen)
    graph = ConnectomeGraph(
        np.arange(nodes, dtype=np.int64), np.array(sources, dtype=np.int64),
        np.array(targets, dtype=np.int64),
        rng.integers(1, 20, len(sources)).astype(np.float32),
        np.where(rng.random(nodes) < 0.2, -1, 1).astype(np.int8),
        {"source": "SYNTHETIC DEMO - NOT MaleCNS", "synthetic": True,
         "seed": seed, "selection": "directed ring plus seeded random edges"})
    graph.validate()
    return graph


# Deliberate receptor-independent model conventions.
TRANSMITTER_SIGNS = {"acetylcholine": 1, "ach": 1, "gaba": -1,
                     "glutamate": -1, "glu": -1, "histamine": -1, "his": -1}


def select_ports(graph: ConnectomeGraph, ports: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Shared deterministic adapter mapping for models and connectivity audits."""
    if ports < 1:
        raise ValueError("ports must be positive")
    n = len(graph.node_ids)
    ports = min(ports, n // 2)
    outgoing = np.bincount(graph.sources, weights=graph.counts, minlength=n)
    incoming = np.bincount(graph.targets, weights=graph.counts, minlength=n)
    inputs = np.argsort(-outgoing, kind="stable")[:ports]
    input_set = set(inputs)
    outputs = np.array([i for i in np.argsort(-incoming, kind="stable")
                        if i not in input_set][:ports], dtype=np.int64)
    return inputs, outputs


def _column(table, candidates: tuple[str, ...], label: str) -> str:
    for name in candidates:
        if name in table.column_names:
            return name
    raise ValueError(f"Missing {label}; expected {candidates}, got {table.column_names}")


def _read_table(path: str | Path):
    import pyarrow.csv as csv
    import pyarrow.feather as feather
    path = Path(path)
    return csv.read_csv(path) if path.suffix.lower() == ".csv" else feather.read_table(path)


def _edge_batches(path: str | Path):
    import pyarrow as pa
    import pyarrow.csv as csv
    import pyarrow.ipc as ipc
    path = Path(path)
    if path.suffix.lower() == ".csv":
        yield from csv.open_csv(path)
    else:
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                yield reader.get_batch(index)


def import_malecns(annotations: str | Path, neurotransmitters: str | Path,
                   weights: str | Path, output: str | Path, max_nodes: int = 256,
                   min_synapses: int = 1, superclass: str = "cb_intrinsic") -> dict:
    """Deterministic induced subset; sorted body IDs are not a task-optimized selection."""
    import pyarrow as pa
    import pyarrow.compute as pc
    if max_nodes < 4 or min_synapses < 1:
        raise ValueError("max_nodes >= 4 and min_synapses >= 1 required")
    table = _read_table(annotations)
    id_col = _column(table, ("bodyId", "body", "body_id"), "annotation ID")
    if not {"status", "superclass"}.issubset(table.column_names):
        raise ValueError("Annotations must include status and superclass to exclude fragments")
    rows = table.select([id_col, "status", "superclass"]).to_pylist()
    eligible = {int(row[id_col]) for row in rows
                if row["status"] == "Traced" and row["superclass"] == superclass}
    nt_table = _read_table(neurotransmitters)
    nt_id = _column(nt_table, ("body", "bodyId", "body_id"), "transmitter ID")
    nt_name = _column(nt_table, ("consensus_nt", "consensusNt"), "consensus transmitter")
    nt_table = nt_table.select([nt_id, nt_name])
    nt_table = nt_table.filter(pc.is_in(nt_table[nt_id], value_set=pa.array(sorted(eligible), type=pa.int64())))
    signs_by_id = {}
    for row in nt_table.to_pylist():
        if row[nt_id] is None or row[nt_name] is None:
            continue
        sign = TRANSMITTER_SIGNS.get(str(row[nt_name]).strip().lower())
        if sign is not None:
            signs_by_id[int(row[nt_id])] = sign
    selected = sorted(signs_by_id)[:max_nodes]
    if len(selected) < 4:
        raise ValueError("Fewer than four eligible traced neurons have supported transmitters")
    index = {body: i for i, body in enumerate(selected)}
    node_ids = np.array(selected, dtype=np.int64)
    selected_arrow = pa.array(node_ids)
    source_parts, target_parts, count_parts = [], [], []
    rows_scanned = 0
    for batch in _edge_batches(weights):
        names = batch.schema.names
        if not {"body_pre", "body_post", "weight"}.issubset(names):
            raise ValueError(f"Weights require body_pre, body_post, weight; got {names}")
        src, dst, counts = (batch.column(names.index(name)) for name in ("body_pre", "body_post", "weight"))
        mask = pc.and_(pc.and_(pc.is_in(src, value_set=selected_arrow),
                              pc.is_in(dst, value_set=selected_arrow)),
                       pc.greater_equal(counts, min_synapses))
        kept = batch.filter(pc.fill_null(mask, False))
        rows_scanned += batch.num_rows
        if kept.num_rows:
            source_parts.extend(index[int(body)] for body in kept.column(names.index("body_pre")).to_pylist())
            target_parts.extend(index[int(body)] for body in kept.column(names.index("body_post")).to_pylist())
            count_parts.extend(kept.column(names.index("weight")).to_pylist())
    if not source_parts:
        raise ValueError("Induced subset has no edges; increase max_nodes or change superclass")
    pairs = np.column_stack([source_parts, target_parts]).astype(np.int64)
    pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    counts = np.bincount(inverse, weights=count_parts).astype(np.float32)
    active = np.unique(pairs)
    remap = np.full(len(selected), -1, dtype=np.int64)
    remap[active] = np.arange(len(active))
    graph = ConnectomeGraph(
        node_ids[active], remap[pairs[:, 0]], remap[pairs[:, 1]], counts,
        np.array([signs_by_id[int(body)] for body in node_ids[active]], dtype=np.int8),
        {"source": "MaleCNS v1.0", "synthetic": False,
         "source_page": "https://male-cns.janelia.org/download/", "license": "CC-BY-4.0",
         "superclass": superclass, "selection": "lowest sorted eligible IDs; isolated nodes removed",
         "max_nodes": max_nodes, "min_synapses": min_synapses, "rows_scanned": rows_scanned,
         "eligible_with_supported_nt": len(signs_by_id),
         "unknown_and_neuromodulatory_nt": "excluded",
         "sign_convention": "ACh +; GABA/Glu/His -; simplified, receptor-independent",
         "files": [str(Path(path).resolve()) for path in (annotations, neurotransmitters, weights)]})
    file_records = []
    for path in (annotations, neurotransmitters, weights):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            while chunk := handle.read(4 * 1024 * 1024):
                digest.update(chunk)
        file_records.append({"path": str(Path(path).resolve()), "bytes": Path(path).stat().st_size,
                             "sha256": digest.hexdigest()})
    graph.metadata["file_fingerprints"] = file_records
    graph.save(output)
    return graph.summary()
