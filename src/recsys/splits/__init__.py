"""Time-aware splitting and leakage checks."""

from recsys.splits.temporal import SplitResult, global_temporal_split
from recsys.splits.per_user import per_user_chronological_split

__all__ = ["SplitResult", "global_temporal_split", "per_user_chronological_split"]
