
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from metacoop.workflows import load_workflow


def _load_run(script_path: Path):
    spec = importlib.util.spec_from_file_location(
        f"a5_script_{script_path.stem}_{abs(hash(script_path))}", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def run_task(workflow: str, task_id: str, semantic_path: str,
             inputs: list[str], outputs: list[str], workdir: str,
             script_path: str | None = None) -> int:
    graph, _ = load_workflow(workflow)
    task = graph.task(task_id)
    semantic = json.loads(Path(semantic_path).read_text(encoding="utf-8"))

    view: dict[str, Any] = {"semantic": semantic, "projection": dict(task.projection)}
    for item in inputs:
        name, _, path = item.partition("=")
        if path.endswith(".json"):
            view[name] = json.loads(Path(path).read_text(encoding="utf-8"))
        else:
            view[name] = pd.read_parquet(path)

    if script_path is not None:
        produced = _load_run(Path(script_path))(task, view)
    else:
        from metacoop.tasks import TASK_RUNNERS

        produced = TASK_RUNNERS[task_id](task, view)

    items = produced if isinstance(produced, (list, tuple)) else [produced]
    if len(items) != len(outputs):
        print(f"输出数量不符：{len(items)} != {len(outputs)}", file=sys.stderr)
        return 1
    for item, spec in zip(items, outputs):
        _, _, path = spec.partition("=")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(item, pd.DataFrame):
            item.to_parquet(out, index=False)
        else:
            out.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A5 Snakemake 任务 shim")
    parser.add_argument("--script", default=None)
    parser.add_argument("workflow")
    parser.add_argument("task_id")
    parser.add_argument("semantic_json")
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--output", action="append", default=[])
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args(argv)
    return run_task(args.workflow, args.task_id, args.semantic_json,
                    args.input, args.output, args.workdir, args.script)


if __name__ == "__main__":
    raise SystemExit(main())
