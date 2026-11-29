
from __future__ import annotations

from dataclasses import dataclass, field


class AmbiguousSemantics(KeyError):
    pass


class UnknownSemanticRef(KeyError):
    pass


@dataclass(frozen=True)
class SemanticRef:

    key: str
    scope: str = ""

    def label(self) -> str:
        return f"{self.key}#{self.scope}" if self.scope else self.key


@dataclass(frozen=True)
class FrameDigestSpec:

    primary_keys: tuple[str, ...] = ()
    row_order_sensitive: bool = False
    column_order_sensitive: bool = False
    float_rtol: float | None = None
    float_atol: float | None = None
    extra: dict = field(default_factory=dict)


def resolve_scope(candidates: dict[tuple[str, str], object], key: str, scope: str) -> object:
    exact = [(k, s, v) for (k, s), v in candidates.items() if k == key and s == scope]
    if len(exact) > 1:
        raise AmbiguousSemantics(f"语义键 {key}#{scope} 存在多个候选")
    if exact:
        return exact[0][2]
    if scope:
        inherited = [(k, s, v) for (k, s), v in candidates.items() if k == key and s == ""]
        if len(inherited) > 1:
            raise AmbiguousSemantics(f"语义键 {key} 的 global 候选冲突")
        if inherited:
            return inherited[0][2]
    raise UnknownSemanticRef(f"未声明的语义键：{key}#{scope}")
