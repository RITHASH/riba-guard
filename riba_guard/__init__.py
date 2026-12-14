"""riba-guard: Runtime Failure Detection, 6-DOF Recovery, Safe Halt, and Failure Flywheel for VLAs."""

from riba_guard.flywheel import FailureRecorder
from riba_guard.recovery import RecoveryConfig, RecoveryController, RecoveryEvent
from riba_guard.watchdog import (
    FailureWatchdog,
    LedoitWolfMahalanobis,
    WatchdogConfig,
    WatchdogDecision,
    compute_acc_scores,
    slice_llmd_features,
)
from riba_guard.wrapper import GuardedPolicy, GuardStatus

__all__ = [
    "FailureRecorder",
    "FailureWatchdog",
    "GuardStatus",
    "GuardedPolicy",
    "LedoitWolfMahalanobis",
    "RecoveryConfig",
    "RecoveryController",
    "RecoveryEvent",
    "WatchdogConfig",
    "WatchdogDecision",
    "compute_acc_scores",
    "slice_llmd_features",
]

__version__ = "0.1.0"
