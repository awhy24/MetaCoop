
from .association import TASK_RUNNERS as _ASSOC_RUNNERS
from .meta import TASK_RUNNERS as _META_RUNNERS
from .qc import TASK_RUNNERS as _QC_RUNNERS
from .synth import make_assoc_dataset, make_cohort_effects, make_raw_counts

TASK_RUNNERS: dict[str, object] = {
    **_QC_RUNNERS,
    **_ASSOC_RUNNERS,
    **_META_RUNNERS,
}

__all__ = [
    "TASK_RUNNERS",
    "make_raw_counts",
    "make_assoc_dataset",
    "make_cohort_effects",
]
