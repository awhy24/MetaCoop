
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..core.graph import SemanticGraph
from ..core.types import Artifact, SemanticKey, Task

WORKFLOW_DIR = Path(__file__).parent


def load_workflow(name_or_path: str | Path) -> tuple[SemanticGraph, dict[str, Any]]:
    path = Path(name_or_path)
    if path.suffix == "":
        path = WORKFLOW_DIR / f"{path}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"工作流定义不存在：{path}")

    spec: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    graph = SemanticGraph()

    for key, value in spec.get("semantics", {}).items():
        graph.add_semantic(SemanticKey(key=key, value=value, version=1))

    for artifact_id, meta in spec.get("artifacts", {}).items():
        name, _, version = artifact_id.partition("@")
        graph.add_artifact(
            Artifact(
                artifact_id=artifact_id,
                name=name,
                version=int(version or 1),
                schema_ref=str(meta.get("schema_ref", "")),
            )
        )

    for entry in spec.get("tasks", []):
        contracts = entry.get("contracts", [])
        if isinstance(contracts, dict):
            by_output = {str(k): list(v) for k, v in contracts.items()}
            flat: list[str] = sorted({cid for ids in by_output.values() for cid in ids})
        else:
            by_output = {}
            flat = list(contracts)
        graph.add_task(
            Task(
                task_id=entry["id"],
                code_version=entry["code_version"],
                env_version=spec.get("env_version", "env/local"),
                seed=entry.get("seed", spec.get("seed")),
                inputs=list(entry.get("inputs", [])),
                outputs=list(entry.get("outputs", [])),
                projection=dict(entry.get("projection", {})),
                contracts=flat,
                contracts_by_output=by_output,
                computation_contract_version=str(spec.get("version", 1)),
            )
        )

    for upstream, downstream in spec.get("control", []):
        graph.add_control(upstream, downstream)

    graph.check_acyclic()
                                       
    produced = {
        out
        for entry in spec.get("tasks", [])
        for out in entry.get("outputs", [])
    }
    external_inputs = [a for a in spec.get("artifacts", {}) if a not in produced]
    graph.validate_structure(external_inputs=external_inputs)
    return graph, spec


def load_semantics(spec: dict[str, Any]) -> dict[str, Any]:
    return dict(spec.get("semantics", {}))
