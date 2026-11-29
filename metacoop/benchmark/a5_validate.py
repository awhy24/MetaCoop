
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="A5 独立验证作业")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--validator", required=True)
    parser.add_argument("--semantic", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--contracts", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from metacoop.core import contracts
    from metacoop.core.types import Artifact

    previous = contracts.VALIDATOR_VERSION
    contracts.VALIDATOR_VERSION = str(args.validator)
    try:
        semantic = json.loads(Path(args.semantic).read_text(encoding="utf-8"))
        path = Path(args.artifact)
        payload = (
            pd.read_parquet(path) if path.suffix == ".parquet"
            else json.loads(path.read_text(encoding="utf-8"))
        )
        artifact_id = path.stem.replace("_v", "@", 1)
        artifact = Artifact(
            artifact_id=artifact_id, name=artifact_id.split("@")[0],
            version=int(artifact_id.split("@")[1]) if "@" in artifact_id else 1,
            schema_ref="", payload=payload,
        )
        report = {"validator": str(args.validator), "artifact": artifact_id, "checks": []}
        for contract_id in args.contracts.split(","):
            contract_id = contract_id.strip()
            if contract_id not in contracts.REGISTRY:
                continue
            try:
                evidence = contracts.validate(artifact, contract_id,
                                              projection={}, semantic=semantic)
                report["checks"].append({
                    "contract_id": evidence.contract_id,
                    "verdict": evidence.verdict.value,
                    "validator_version": evidence.validator_version,
                    "details": {k: str(v)[:200] for k, v in dict(evidence.details).items()},
                })
            except Exception as exc:                
                                                  
                                           
                report["checks"].append({
                    "contract_id": contract_id,
                    "verdict": "ERROR",
                    "validator_version": str(args.validator),
                    "details": {"error": f"{type(exc).__name__}: {exc}"[:200]},
                })
        report["overall"] = (
            "PASS" if report["checks"]
            and all(c["verdict"] == "PASS" for c in report["checks"]) else "FAIL"
        )
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0
    finally:
        contracts.VALIDATOR_VERSION = previous


if __name__ == "__main__":
    raise SystemExit(main())
