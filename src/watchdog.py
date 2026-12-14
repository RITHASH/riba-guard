"""Backward-compatible re-export of `riba_guard.watchdog` for benchmark scripts."""

from riba_guard.watchdog import (  # noqa: F401
    FailureWatchdog,
    LedoitWolfMahalanobis,
    WatchdogConfig,
    WatchdogDecision,
    compute_acc_scores,
    slice_llmd_features,
)

__all__ = [
    "FailureWatchdog",
    "LedoitWolfMahalanobis",
    "WatchdogConfig",
    "WatchdogDecision",
    "compute_acc_scores",
    "slice_llmd_features",
]
