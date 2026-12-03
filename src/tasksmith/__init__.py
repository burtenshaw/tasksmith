"""Tasksmith: seed intake, two-track complexity evolution, parity gating, and RL calibration."""

from __future__ import annotations

__version__ = "0.1.0"

from tasksmith.models import (
    CalibrationSummary,
    CalibrationTaskRecord,
    ContrastiveExample,
    ControlTrialReceipt,
    GateReceipt,
    InformationPartitionReport,
    OperatorSpec,
    ParityVerdict,
    PipectlEvent,
    RankedCandidate,
    RolloutAttempt,
    SeedEnvelope,
    SeedKind,
    SiblingCandidate,
    SolutionArtifact,
    StructuralFeatures,
    TrackKind,
)
from tasksmith.submissions import retain_submission

__all__ = [
    "__version__",
    "CalibrationSummary",
    "CalibrationTaskRecord",
    "ContrastiveExample",
    "ControlTrialReceipt",
    "GateReceipt",
    "InformationPartitionReport",
    "OperatorSpec",
    "ParityVerdict",
    "PipectlEvent",
    "RankedCandidate",
    "RolloutAttempt",
    "SeedEnvelope",
    "SeedKind",
    "SiblingCandidate",
    "SolutionArtifact",
    "StructuralFeatures",
    "TrackKind",
    "retain_submission",
]
