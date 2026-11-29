
from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from .runner import DEFAULT_CONFIG, RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SHIM = "metacoop.benchmark.a5_task"


VALIDATOR_DECLARATIONS = ("undeclared", "params", "separate_rule")


def _write_snakefile(workdir: Path, workflow: str, *,
                     validator_declaration: str = "undeclared") -> None:
    from metacoop.workflows import load_workflow

    if validator_declaration not in VALIDATOR_DECLARATIONS:
        raise ValueError(f"未知的验证器声明方式：{validator_declaration}")

    graph, spec = load_workflow(workflow)

    def path_of(artifact_id: str) -> str:
        schema_ref = graph.artifact(artifact_id).schema_ref or ""
        suffix = ".json" if schema_ref.startswith("record/") else ".parquet"
        return f"data/{artifact_id.replace('@', '_v')}{suffix}"

    lines = [f"# A5 Snakemake workflow for {workflow}（自动生成）",
             f"# validator_declaration={validator_declaration}", ""]
    produced = {o for t in graph.tasks() for o in graph.task(t).outputs}
                                            
    validated_artifacts = {
        "qc": ("qc_freq@1", "filtered_freq@1", "freq_matrix@1"),
        "association": ("assoc_q@1",),
        "meta": ("meta_q@1",),
    }[workflow]
    all_outputs = sorted({path_of(o) for t in graph.tasks() for o in graph.task(t).outputs})
    if validator_declaration == "separate_rule":
        all_outputs = sorted(set(all_outputs)
                             | {f"{path_of(o)}.validation.json" for o in validated_artifacts
                                if o in produced})
    lines.append("rule all:\n    input: " + ", ".join(f'"{o}"' for o in all_outputs) + "\n")
    exe = sys.executable.replace("\\", "/")
    for task_id in graph.topological_tasks():
        task = graph.task(task_id)
                                             
        inputs = [f'"scripts/{task_id}.py"', '"semantic.json"'] + [
            f'"{path_of(i)}"' for i in task.inputs
        ]
        outputs = ", ".join(f'"{path_of(o)}"' for o in task.outputs)
        in_args = " ".join(
            f"--input {i}={{input[{n + 2}]}}" for n, i in enumerate(task.inputs)
        )
        out_args = " ".join(
            f"--output {o}={{output[{n}]}}" for n, o in enumerate(task.outputs)
        )
        params_block = ""
        if validator_declaration == "params":
            params_block = '    params:\n        validator=config.get("validator", "1")\n'
        lines.append(
            f"rule {task_id}:\n"
            f"    input: {', '.join(inputs)}\n"
            f"    output: {outputs}\n"
            f"{params_block}"
            f"    shell:\n"
            f'        "{exe} -m {SHIM} --script scripts/{task_id}.py'
            f" {workflow} {task_id} semantic.json"
            f" {in_args} {out_args} --workdir {workdir.as_posix()}\"\n"
        )
    if validator_declaration == "separate_rule":
                                                     
                                              
                                             
        contracts_for = {
            "qc": {
                "qc_freq@1": "K02,K10",
                "filtered_freq@1": "K02,K10",
                "freq_matrix@1": "K02",
            },
            "association": {"assoc_q@1": "K05,K06,K07"},
            "meta": {"meta_q@1": "K09,K11,K12"},
        }[workflow]
        for artifact_id, contract_ids in sorted(contracts_for.items()):
            if artifact_id not in produced:
                continue
            safe = artifact_id.replace("@", "_v").replace(".", "_")
            lines.append(
                f"rule validate_{safe}:\n"
                f"    input: \"{path_of(artifact_id)}\", \"semantic.json\"\n"
                f"    output: \"{path_of(artifact_id)}.validation.json\"\n"
                f"    params:\n        validator=config.get(\"validator\", \"1\")\n"
                f"    shell:\n"
                f'        "{exe} -m metacoop.benchmark.a5_validate'
                f" --workflow {workflow} --validator {{params.validator}}"
                f" --semantic semantic.json --artifact {{input[0]}}"
                f" --contracts {contract_ids} --output {{output}}\"\n"
            )
    (workdir / "Snakefile").write_text("\n".join(lines), encoding="utf-8")


def _artifact_path(workdir: Path, artifact_id: str, schema_ref: str = "") -> Path:
    suffix = ".json" if (schema_ref or "").startswith("record/") else ".parquet"
    return workdir / "data" / f"{artifact_id.replace('@', '_v')}{suffix}"


def _write_inputs(workdir: Path, workflow: str,
                  input_payloads: Mapping[str, Any], semantic: Mapping[str, Any]) -> None:
    from metacoop.workflows import load_workflow

    graph, _ = load_workflow(workflow)
    (workdir / "data").mkdir(parents=True, exist_ok=True)
    (workdir / "plugins").mkdir(exist_ok=True)
    for artifact_id, payload in input_payloads.items():
        path = _artifact_path(workdir, artifact_id, graph.artifact(artifact_id).schema_ref)
        if isinstance(payload, pd.DataFrame):
            payload.to_parquet(path, index=False)
        else:
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (workdir / "semantic.json").write_text(
        json.dumps(dict(semantic), ensure_ascii=False), encoding="utf-8")


def _write_if_changed(path: Path, content: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _write_plugins(workdir: Path, workflow: str,
                   overrides: Mapping[str, Callable[..., Any]] | None) -> None:
    import inspect

    scripts = workdir / "scripts"
    if scripts.exists():
        shutil.rmtree(scripts)
    scripts.mkdir()
    header = (
        "from __future__ import annotations\n"
        "import pandas as pd\nimport numpy as np\n"
        "from typing import Any\nfrom collections.abc import Mapping\n"
        "from metacoop.tasks import qc, association, meta\n"
        "from metacoop.tasks.qc import QC_COLUMNS\n\n"
    )
    clean_wrapper = (
        "\n\nfrom metacoop.tasks import TASK_RUNNERS\n\n"
        "def run(task, view):\n"
        "    return TASK_RUNNERS[task.task_id](task, view)\n"
    )
    overrides = dict(overrides or {})
    from metacoop.workflows import load_workflow

    graph, _ = load_workflow(workflow)
    for task_id in graph.tasks():
        target = scripts / f"{task_id}.py"
        if task_id in overrides:
            func = overrides[task_id]
            source = inspect.getsource(func)
            content = header + source + f"\n\nrun = {func.__name__}\n"
        else:
            content = header + clean_wrapper
        _write_if_changed(target, content)


def _run_snakemake(workdir: Path, dry_run: bool = False,
                   validator: str | None = None) -> tuple[bool, str]:
    import os

    cmd = [
        sys.executable, "-m", "snakemake",
        "-s", str(workdir / "Snakefile"),
        "--cores", "1",
        "--config", f"workdir={workdir.as_posix()}",
    ]
    if validator is not None:
        cmd += ["--config", f"validator={validator}"]
    if dry_run:
        cmd.append("--dry-run")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + ";" + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        cmd, cwd=workdir, capture_output=True, text=True,
        env=env, timeout=600,
    )
    output = proc.stdout + proc.stderr
    return proc.returncode == 0, output


def _count_jobs(dry_output: str) -> int:
    compute, validate = _count_jobs_by_kind(dry_output)
    return compute + validate


def _count_jobs_by_kind(dry_output: str) -> tuple[int, int]:
    stats_match = re.search(r"Job stats:\n(.*?)(?:\n\n|\Z)", dry_output, re.DOTALL)
    if not stats_match:
        match = re.search(r"Executing (\d+) jobs", dry_output)
        return (int(match.group(1)) if match else 0), 0
    compute = validate = 0
    for line in stats_match.group(1).splitlines():
        row = re.match(r"^([A-Za-z_]\w*)\s+(\d+)\s*$", line.strip())
        if not row or row.group(1) in ("all", "total"):
            continue
        if row.group(1).startswith("validate_"):
            validate += int(row.group(2))
        else:
            compute += int(row.group(2))
    return compute, validate


def _write_semantic(workdir: Path, semantic: Mapping[str, Any]) -> None:
    _write_if_changed(
        workdir / "semantic.json",
        json.dumps(dict(semantic), ensure_ascii=False, sort_keys=True),
    )


def run_a5_case(
    *,
    case: Mapping[str, Any],
    oracle_side: Mapping[str, Any],
    input_payloads: Mapping[str, Any],
    truth: Any,
    injected_overrides: Mapping[str, Callable[..., Any]] | None,
    fixed_overrides: Mapping[str, Callable[..., Any]] | None,
    semantic_prime: Mapping[str, Any],
    judge_fn: Callable[..., Any],
    semantic_repair: Mapping[str, Any] | None = None,
    validator_declaration: str = "undeclared",
    validator_prime: str = "1",
    validator_repair: str = "1",
    work_root: Path = RESULTS_DIR / "v2" / "a5_workdirs",
) -> dict[str, Any]:
    workflow = str(case["workflow_id"])
    semantic_repair = semantic_repair if semantic_repair is not None else semantic_prime
    work_root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=f"a5-{case.get('case_id', 'x')}-", dir=work_root))

    try:
        _write_snakefile(workdir, workflow, validator_declaration=validator_declaration)
        _write_inputs(workdir, workflow, input_payloads, semantic_prime)

                           
        _write_plugins(workdir, workflow, injected_overrides)
        _write_semantic(workdir, semantic_prime)
        ok_prime, out_prime = _run_snakemake(workdir, validator=validator_prime)
        if not ok_prime:
            return {"error": f"prime 失败：{out_prime[-300:]}", "recomputed": -1,
                    "passed": False, "workdir": str(workdir)}

                                         
                                           
        import time

        time.sleep(1.2)

                                                     
        _write_plugins(workdir, workflow, fixed_overrides)
        _write_semantic(workdir, semantic_repair)
        _, dry = _run_snakemake(workdir, dry_run=True, validator=validator_repair)
        compute_jobs, validate_jobs = _count_jobs_by_kind(dry)
        n_jobs = compute_jobs + validate_jobs
        ok_repair, out_repair = _run_snakemake(workdir, validator=validator_repair)

                          
        produced = {}
        from metacoop.workflows import load_workflow

        graph, _ = load_workflow(workflow)
        from .phase_a import _judge_artifacts

        for name in _judge_artifacts(workflow):
            task_outputs = {o for t in graph.tasks() for o in graph.task(t).outputs}
            if name in task_outputs:
                path = _artifact_path(workdir, name, graph.artifact(name).schema_ref)
                if path.exists():
                    produced[name] = (
                        pd.read_parquet(path)
                        if path.suffix == ".parquet"
                        else json.loads(path.read_text(encoding="utf-8"))
                    )
        result = judge_fn(workflow, case, truth, produced)
        return {
            "recomputed": n_jobs,
            "compute_jobs": compute_jobs,
            "validate_jobs": validate_jobs,
            "validator_declaration": validator_declaration,
            "validator_prime": str(validator_prime),
            "validator_repair": str(validator_repair),
            "passed": bool(ok_repair and result.passed),
            "oracle_passed": bool(result.passed),
            "snakemake_ok": bool(ok_repair),
            "workdir": str(workdir),
            "reasons": result.reasons[:5],
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
