
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx

from .types import Artifact, EdgeKind, SemanticKey, Task


class CycleError(ValueError):
    pass


class SemanticGraph:
    def __init__(self) -> None:
        self._g: nx.DiGraph = nx.DiGraph()
        self._tasks: dict[str, Task] = {}
        self._artifacts: dict[str, Artifact] = {}
        self._semantics: dict[str, SemanticKey] = {}

                              

    def add_semantic(self, key: SemanticKey) -> str:
        node = key.node_id
        self._g.add_node(node, kind="S")
        self._semantics[node] = key
        return node

    def add_artifact(self, artifact: Artifact) -> str:
        node = self._artifact_node(artifact.artifact_id)
        existing = self._artifacts.get(artifact.artifact_id)
        if existing is not None and existing.digest and artifact.digest and existing.digest != artifact.digest:
            raise ValueError(
                f"产物不可变，禁止改写：{artifact.artifact_id}；请建新版本"
            )
        self._g.add_node(node, kind="A")
        self._artifacts[artifact.artifact_id] = artifact
        return node

    def add_task(self, task: Task) -> str:
        node = self._task_node(task.task_id)
        self._g.add_node(node, kind="T")
        self._tasks[task.task_id] = task

        for artifact_id in task.inputs:
            self.ensure_placeholder(artifact_id)
            self._g.add_edge(self._artifact_node(artifact_id), node, kind=EdgeKind.CONSUMES)
        for artifact_id in task.outputs:
            self.ensure_placeholder(artifact_id)
            self._g.add_edge(node, self._artifact_node(artifact_id), kind=EdgeKind.PRODUCES)
        for key, scope in task.projection.items():
            if not any(e.key == key for e in self._semantics.values()):
                raise KeyError(
                    f"任务 {task.task_id} 投影引用了未登记的语义键：{key}#{scope}（fail closed）"
                )
            source = self._find_semantic_node(key, scope)
            if source is not None:
                self._g.add_edge(source, node, kind=EdgeKind.DEPENDS)
        return node

    def add_control(self, upstream_task: str, downstream_task: str) -> None:
        for task_id in (upstream_task, downstream_task):
            if task_id not in self._tasks:
                raise KeyError(f"未注册的任务：{task_id}")
        self._g.add_edge(
            self._task_node(upstream_task),
            self._task_node(downstream_task),
            kind=EdgeKind.CONTROL,
        )

    def ensure_placeholder(self, artifact_id: str, schema_ref: str = "") -> None:
        node = self._artifact_node(artifact_id)
        if node not in self._g:
            self.add_artifact(Artifact(artifact_id=artifact_id, name=artifact_id, schema_ref=schema_ref))

                                 

    def check_acyclic(self) -> None:
        if not nx.is_directed_acyclic_graph(self._g):
            cycle = nx.find_cycle(self._g)
            raise CycleError(f"执行图存在环：{cycle}")

    def task(self, task_id: str) -> Task:
        return self._tasks[task_id]

    def artifact(self, artifact_id: str) -> Artifact:
        return self._artifacts[artifact_id]

    def tasks(self) -> list[str]:
        return list(self._tasks)

    def edges(self) -> list[tuple[str, str, EdgeKind]]:
        return [(u, v, data["kind"]) for u, v, data in self._g.edges(data=True)]

    def semantics(self) -> dict[str, Any]:
        return {entry.key: entry.value for entry in self._semantics.values()}

    def producer_of(self, artifact_id: str) -> str | None:
        node = self._artifact_node(artifact_id)
        if node not in self._g:
            return None
        for predecessor in self._g.predecessors(node):
            if self._g.nodes[predecessor]["kind"] == "T":
                return self._raw_task_id(predecessor)
        return None

    def semantic_value(self, key: str, scope: str = "") -> object:
        return self.resolve_semantic(key, scope)

    def resolve_semantic(self, key: str, scope: str = "") -> object:
        from .semantics import resolve_scope

        return resolve_scope(
            {(e.key, e.scope): e.value for e in self._semantics.values()}, key, scope
        )

    def resolved_semantics(self, projection: Mapping[str, str] | None = None) -> dict[str, Any]:
        if not projection:
            flat: dict[str, Any] = {}
            for entry in self._semantics.values():
                if entry.key in flat and flat[entry.key] != entry.value:
                    from .semantics import AmbiguousSemantics

                    raise AmbiguousSemantics(
                        f"语义键 {entry.key} 存在多个作用域且值不同，扁平视图有歧义"
                    )
                flat[entry.key] = entry.value
            return flat
        return {key: self.resolve_semantic(key, scope) for key, scope in projection.items()}

    def update_semantic(self, key: str, value: object, scope: str = "") -> None:
        for entry in self._semantics.values():
            if entry.key == key and entry.scope == scope:
                entry.value = value
                entry.version += 1
                return
        raise KeyError(f"未登记的语义键：{key}#{scope}")

    def control_upstreams(self, task_id: str) -> list[str]:
        node = self._task_node(task_id)
        if node not in self._g:
            return []
        return [
            self._raw_task_id(n)
            for n in self._g.predecessors(node)
            if self._g.nodes[n]["kind"] == "T"
        ]

    def validate_structure(self, external_inputs: Iterable[str] = ()) -> None:
        self.check_acyclic()
        external = set(external_inputs)

        producers: dict[str, str] = {}
        for task_id in self.tasks():
            task = self._tasks[task_id]
            for out in task.outputs:
                if out in producers:
                    raise ValueError(
                        f"产物 {out} 有多个 producer：{producers[out]} 与 {task_id}"
                    )
                producers[out] = task_id

        for task_id in self.tasks():
            task = self._tasks[task_id]
            for artifact_id in task.inputs:
                if artifact_id in external:
                    continue
                if self.producer_of(artifact_id) is None:
                    raise ValueError(
                        f"任务 {task_id} 的输入 {artifact_id} 无 producer 且未声明为外部输入"
                    )
            for key in task.projection:
                if not any(e.key == key for e in self._semantics.values()):
                    raise KeyError(f"任务 {task_id} 投影引用了未登记的语义键：{key}")
            connected = bool(task.inputs or task.outputs)
            if not connected:
                node = self._task_node(task_id)
                if not any(self._g.nodes[n]["kind"] == "T" for n in self._g.predecessors(node)) and not any(
                    self._g.nodes[n]["kind"] == "T" for n in self._g.successors(node)
                ):
                    raise ValueError(f"孤立任务：{task_id}")

    def semantic_nodes(self, keys: Iterable[str] | None = None) -> list[str]:
        if keys is None:
            return list(self._semantics)
        wanted = set(keys)
        return [n for n, e in self._semantics.items() if e.key in wanted]

    def topological_tasks(self) -> list[str]:
        order: list[str] = []
        for node in nx.topological_sort(self._g):
            if self._g.nodes[node]["kind"] == "T":
                order.append(self._raw_task_id(node))
        return order

    def reachable_tasks(self, roots: Iterable[str], include_semantic: bool = True) -> list[str]:
        nodes: set[str] = set()
        for rid in roots:
            node = self._resolve(rid)
            if node is not None:
                nodes.add(node)
        if not nodes:
            return []
        if include_semantic:
            graph = self._g
        else:
            graph = self._g.edge_subgraph(
                [(u, v) for u, v, d in self._g.edges(data=True) if d["kind"] is not EdgeKind.DEPENDS]
            )
        reached = set(nodes)
        for node in nodes:
            reached.update(nx.descendants(graph, node))
        rank = {tid: i for i, tid in enumerate(self.topological_tasks())}
        tasks = [
            self._raw_task_id(n) for n in reached if n in graph.nodes and self._g.nodes[n]["kind"] == "T"
        ]
        return sorted(tasks, key=lambda t: rank[t])

    def upstream_tasks(self, task_id: str) -> list[str]:
        node = self._task_node(task_id)
        ancestors = nx.ancestors(self._g, node)
        return [
            self._raw_task_id(n) for n in ancestors if self._g.nodes[n]["kind"] == "T"
        ]

    def input_artifacts(self, task_id: str) -> list[str]:
        return list(self.task(task_id).inputs)

                              

    @staticmethod
    def _task_node(task_id: str) -> str:
        return f"T:{task_id}"

    @staticmethod
    def _artifact_node(artifact_id: str) -> str:
        return f"A:{artifact_id}"

    @staticmethod
    def _raw_task_id(node: str) -> str:
        return node.split(":", 1)[1]

    def _find_semantic_node(self, key: str, scope: str) -> str | None:
        candidates = [
            n
            for n, e in self._semantics.items()
            if e.key == key and e.scope in ("", scope)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda n: (self._semantics[n].version, n))

    def _resolve(self, ref: str) -> str | None:
        for node in (f"T:{ref}", f"A:{ref}", ref):
            if node in self._g:
                return node
        return None
