"""Tasksmith: seed intake, two-track complexity evolution, parity gating, and RL calibration."""

from __future__ import annotations

from importlib.metadata import version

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

__version__ = version("tasksmith")

__all__ = [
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
    "__version__",
    "retain_submission",
]
