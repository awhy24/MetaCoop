
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .semantics import FrameDigestSpec
from .types import Artifact, Certificate, Evidence, Verdict, canonical_digest


def _resolve_projection_digests(
    projection: Mapping[str, str], semantic: Mapping[str, Any]
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for key, _scope in sorted(projection.items()):
        if key not in semantic:
            from .semantics import UnknownSemanticRef

            raise UnknownSemanticRef(f"证书解析失败，语义键缺失：{key}")
        resolved[key] = canonical_digest({"v": semantic[key]})
    return resolved


def _column_kind(series: pd.Series) -> str:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if isinstance(dtype, pd.StringDtype) or dtype == object:
        return "str"
    return "other"


def _is_na_scalar(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    return isinstance(value, float) and math.isnan(value)


def _typed_cells(series: pd.Series, kind: str, spec: FrameDigestSpec | None) -> list[Any]:
    cells: list[Any] = []
    rtol = spec.float_rtol if spec else None
    atol = spec.float_atol if spec else None
    for value in series.tolist():
        if _is_na_scalar(value):
            cells.append(None)
            continue
        if kind == "float":
            f = float(value)
            if rtol is not None or atol is not None:
                                                            
                tol = (atol or 0.0) + (rtol or 0.0) * abs(f)
                f = round(f / tol) * tol if tol > 0 else f
                cells.append(repr(f))
            else:
                cells.append(repr(f))
        elif kind == "int":
            cells.append(int(value))
        elif kind == "bool":
            cells.append(bool(value))
        else:
            cells.append(str(value))
    return cells


def canonical_frame_digest(
    frame: pd.DataFrame, schema_ref: str, spec: FrameDigestSpec | None = None
) -> str:
    kinds = {str(c): _column_kind(frame[c]) for c in sorted(map(str, frame.columns))}
    columns = list(map(str, frame.columns)) if spec and spec.column_order_sensitive else sorted(
        map(str, frame.columns)
    )
    work = frame.copy()
    work.columns = list(map(str, work.columns))

    if spec and spec.primary_keys:
        missing = [k for k in spec.primary_keys if k not in work.columns]
        if missing:
            raise ValueError(f"主键列不存在：{missing}")
        duplicated = work.duplicated(subset=list(spec.primary_keys), keep=False)
        if duplicated.any():
            raise ValueError(
                f"重复主键：{spec.primary_keys}（{int(duplicated.sum())} 行）"
            )
        order_cols: list[str] = list(spec.primary_keys)
    else:
        order_cols = columns

    body_frame = work.reindex(columns=columns)
    if not spec or not spec.row_order_sensitive:
        body_frame = body_frame.sort_values(
            by=order_cols, kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    body = {
        col: _typed_cells(body_frame[col], kinds[col], spec) for col in columns
    }
    return canonical_digest({"schema": schema_ref, "kinds": kinds, "body": body})


def frame_column_kinds(frame: pd.DataFrame) -> dict[str, str]:
    return {str(c): _column_kind(frame[c]) for c in sorted(map(str, frame.columns))}



class CertificateState:

    CURRENT = "CURRENT"
    STALE_RULE = "STALE_RULE"
    STALE_DIGEST = "STALE_DIGEST"
    STALE_PROJECTION = "STALE_PROJECTION"
    STALE_RELATED = "STALE_RELATED"                    
    MISSING = "MISSING"
    NOT_REQUIRED = "NOT_REQUIRED"                   


def ensure_digest(artifact: Artifact) -> Artifact:
    if artifact.digest:
        return artifact
    if isinstance(artifact.payload, pd.DataFrame):
        artifact.digest = canonical_frame_digest(artifact.payload, artifact.schema_ref)
    else:
        artifact.freeze()
    return artifact


class ArtifactStore:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else None
        self._artifacts: dict[str, Artifact] = {}
        self._latest: dict[str, str] = {}
        self._evidence: dict[str, Evidence] = {}
        self._evidence_seq = 0
        self._certificates: dict[tuple[str, str], Certificate] = {}

                              

    @staticmethod
    def _logical(artifact_id: str) -> str:
        return artifact_id.partition("@")[0]

    @staticmethod
    def _version(artifact_id: str) -> int:
        _, _, version = artifact_id.partition("@")
        return int(version) if version.isdigit() else 1

    def resolve(self, artifact_id: str) -> str:
        latest = self._latest.get(self._logical(artifact_id))
        if latest is None:
            return artifact_id
        if self._version(latest) >= self._version(artifact_id):
            return latest
        return artifact_id

    def add(self, artifact: Artifact) -> Artifact:
        existing = self._artifacts.get(artifact.artifact_id)
        if existing is not None and existing.digest != artifact.digest:
            raise ValueError(
                f"产物不可变，禁止改写：{artifact.artifact_id} "
                f"({existing.digest[:16]} -> {artifact.digest[:16]})；请建新版本"
            )
        ensure_digest(artifact)
        self._artifacts[artifact.artifact_id] = artifact
        logical = self._logical(artifact.artifact_id)
        current = self._latest.get(logical)
        if current is None or self._version(artifact.artifact_id) >= self._version(current):
            self._latest[logical] = artifact.artifact_id
        return artifact

    def get(self, artifact_id: str) -> Artifact:
        return self._defensive(self._artifacts[self.resolve(artifact_id)])

    @staticmethod
    def _defensive(artifact: Artifact) -> Artifact:
        payload = artifact.payload
        if isinstance(payload, pd.DataFrame):
            payload = payload.copy(deep=True)
        elif isinstance(payload, dict):
            payload = dict(payload)
        elif isinstance(payload, list):
            payload = list(payload)
        return artifact.model_copy(update={"payload": payload})

    def get_exact(self, artifact_id: str) -> Artifact:
        return self._defensive(self._artifacts[artifact_id])

    def has(self, artifact_id: str) -> bool:
        return self.resolve(artifact_id) in self._artifacts

    def digest_of(self, artifact_id: str) -> str:
        return self._artifacts[self.resolve(artifact_id)].digest

    def next_version_id(self, artifact_id: str) -> str:
        name = self._logical(artifact_id)
        version = max(
            (self._version(a) for a in self._artifacts if self._logical(a) == name),
            default=self._version(artifact_id),
        ) + 1
        return f"{name}@{version}"

    def all(self) -> list[Artifact]:
        return list(self._artifacts.values())

    def versions(self, logical_name: str) -> list[str]:
        return sorted(
            (a for a in self._artifacts if self._logical(a) == logical_name),
            key=self._version,
        )

    def write_payload(self, artifact_id: str) -> Path | None:
        if self.root is None:
            return None
        artifact = self.get(artifact_id)
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{artifact_id.replace(':', '_').replace('@', '_v')}.json"
        target.write_text(
            canonical_digest({"artifact_id": artifact_id, "digest": artifact.digest}),
            encoding="utf-8",
        )
        return target

                                 

    def record_evidence(self, evidence: Evidence) -> Evidence:
        self._evidence_seq += 1
        evidence = evidence.model_copy(
            update={"evidence_id": f"{evidence.evidence_id}|e{self._evidence_seq:06d}"}
        )
        self._evidence[evidence.evidence_id] = evidence
        return evidence

    def evidence(self, evidence_id: str) -> Evidence:
        return self._evidence[evidence_id]

    def all_evidence(self) -> list[Evidence]:
        return list(self._evidence.values())

    def issue_certificate(self, evidence: Evidence) -> Certificate:
        certificate = Certificate(
            artifact_id=self._logical(evidence.artifact_id),
            artifact_digest=evidence.artifact_digest,
            contract_id=evidence.contract_id,
            validator_version=evidence.validator_version,
            target_projection=dict(evidence.target_projection),
            resolved_projection=dict(evidence.resolved_projection),
            validator_digest=evidence.details.get("validator_digest", ""),
            related_content_digests=dict(
                evidence.details.get("related_content_digests", {})
            ),
            verdict=evidence.verdict,
            evidence_id=evidence.evidence_id,
            checked_at=evidence.checked_at,
        )
        self._certificates[(certificate.artifact_id, evidence.contract_id)] = certificate
        return certificate

    def latest_certificate(self, artifact_id: str, contract_id: str) -> Certificate | None:
        return self._certificates.get((self._logical(artifact_id), contract_id))

    def certificates(self) -> list[Certificate]:
        return list(self._certificates.values())

    def restore_certificate(self, certificate: Certificate) -> Certificate:
        self._certificates[(self._logical(certificate.artifact_id), certificate.contract_id)] = certificate
        return certificate

    def certificate_state(
        self,
        artifact_id: str,
        contract_id: str,
        projection: dict[str, str],
        validator_version: str,
        semantic: Mapping[str, Any] | None = None,
        track_validator_revision: bool = True,
        related_content: Mapping[str, str] | None = None,
        track_validation_dependencies: bool = True,
    ) -> str:
        certificate = self.latest_certificate(artifact_id, contract_id)
        if certificate is None or certificate.verdict is not Verdict.PASS:
            return CertificateState.MISSING
        if certificate.artifact_digest != self.digest_of(artifact_id):
            return CertificateState.STALE_DIGEST
        if semantic is not None:
            resolved_now = _resolve_projection_digests(projection, semantic)
            if certificate.resolved_projection and resolved_now != certificate.resolved_projection:
                return CertificateState.STALE_PROJECTION
        elif certificate.target_projection != projection:
            return CertificateState.STALE_PROJECTION
        if (
            track_validation_dependencies
            and certificate.related_content_digests
            and related_content
            and certificate.related_content_digests != dict(related_content)
        ):
            return CertificateState.STALE_RELATED
        if track_validator_revision and certificate.validator_version != validator_version:
            return CertificateState.STALE_RULE
        return CertificateState.CURRENT
