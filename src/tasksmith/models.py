"""Pydantic schemas for seed intake, operator packs, 5-control gating, ranking, and calibration."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SeedKind = Literal[
    "git_pr_or_chain",
    "repo_snapshot",
    "paper_or_spec",
    "messy_world",
    "qa_or_trace",
    "harbor_bundle",
]

TrackKind = Literal["track1", "track2"]

EvolutionEffort = Literal["low", "medium", "high"]

CanonicalRolloutOutcome = Literal["mixed", "all_pass", "all_fail", "insufficient"]

PipectlPhase = Literal["search", "generation", "validation", "rollouts", "training"]

PipectlEventKind = Literal[
    "stage_started",
    "stage_progress",
    "stage_finished",
    "job_tracked",
    "job_status",
    "decision",
    "heartbeat",
    "alert",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GitPrOrChainPayload(StrictModel):
    repo_url: str
    pr_urls: list[str] = Field(min_length=1)
    base_commit: str = Field(min_length=7, max_length=40)
    head_commit: str = Field(min_length=7, max_length=40)
    source_diff_sha256: str | None = None
    language: str = "python"


class RepoSnapshotPayload(StrictModel):
    repo_url: str
    commit_sha: str = Field(min_length=7, max_length=40)
    source_paths: list[str] = Field(min_length=1)
    test_paths: list[str] = Field(default_factory=list)
    anchor_symbols: list[str] = Field(default_factory=list)
    language: str = "python"


class PaperOrSpecPayload(StrictModel):
    spec_title: str = Field(min_length=3)
    domain: str = "general"
    sections: list[str] = Field(default_factory=list)
    equations_or_rules: list[str] = Field(min_length=1)
    reference_inputs: dict[str, Any] = Field(default_factory=dict)


class MessyWorldPayload(StrictModel):
    workflow_template: str = Field(min_length=2)
    world_apps: list[str] = Field(min_length=1)
    world_records_count: int = Field(ge=1)
    seed_int: int = 0
    deliverable_dir: str = "/workspace/outputs"


class QaOrTracePayload(StrictModel):
    question: str = Field(min_length=5)
    gold_answer: str | dict[str, Any] | list[Any] | float | int
    trajectory_steps: int = Field(default=0, ge=0)
    tools_used: list[str] = Field(default_factory=list)


class HarborBundlePayload(StrictModel):
    bundle_path: str
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    docker_image: str | None = None
    workdir: str = "/workspace"
    has_merged_head_tests_source: bool = False
    historical_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    historical_solved: int | None = Field(default=None, ge=0)
    historical_attempts: int | None = Field(default=None, ge=0)


SeedPayload = (
    GitPrOrChainPayload
    | RepoSnapshotPayload
    | PaperOrSpecPayload
    | MessyWorldPayload
    | QaOrTracePayload
    | HarborBundlePayload
)


class SeedEnvelope(StrictModel):
    """Normalized intake record for all 6 supported seed kinds."""

    seed_id: str = Field(min_length=2, max_length=128)
    kind: SeedKind
    track_hint: TrackKind
    license_spdx: str = Field(min_length=2, default="Apache-2.0")
    source_repo: str = ""
    source_dataset: str = ""
    source_pr_url: str = ""
    family_key: str = ""
    instruction_preview: str = ""
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_payload_by_kind(self) -> SeedEnvelope:
        validators: dict[SeedKind, type[BaseModel]] = {
            "git_pr_or_chain": GitPrOrChainPayload,
            "repo_snapshot": RepoSnapshotPayload,
            "paper_or_spec": PaperOrSpecPayload,
            "messy_world": MessyWorldPayload,
            "qa_or_trace": QaOrTracePayload,
            "harbor_bundle": HarborBundlePayload,
        }
        cls = validators[self.kind]
        cls.model_validate(self.payload)
        return self


class HoldoutScreenResult(StrictModel):
    subject_id: str
    passed: bool
    violations: list[str] = Field(default_factory=list)
    checked_manifests: int = 0
    max_shingle_jaccard: float = 0.0


class ContrastiveExample(StrictModel):
    example_id: str
    domain: str
    parent_summary: str
    bad_evolution_anti_pattern: str
    good_evolution_pattern: str
    calibrated_parent_pass_rate: float = Field(ge=0.0, le=1.0)
    calibrated_child_pass_rate: float = Field(ge=0.0, le=1.0)
    sample_instruction: str = Field(min_length=40)


class OperatorSpec(StrictModel):
    track: TrackKind
    name: str
    version: str = "1.0.0"
    effort: EvolutionEffort = "high"
    prompt_text: str
    examples: list[ContrastiveExample] = Field(default_factory=list)


class InformationPartitionReport(StrictModel):
    passed: bool
    word_count: int
    min_words: int = 80
    max_words: int = 180
    leaked_internal_paths: list[str] = Field(default_factory=list)
    leaked_call_chains: list[str] = Field(default_factory=list)
    hint_markers: list[str] = Field(default_factory=list)
    undocumented_test_literals: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ParityVerdict(StrictModel):
    passed: bool
    verdict: Literal["PASS", "FAIL", "ERROR"]
    author_model: str
    reviewer_model: str
    distinct_family_verified: bool
    fn_issues: list[str] = Field(default_factory=list)
    fp_issues: list[str] = Field(default_factory=list)
    brittle_assertions: list[str] = Field(default_factory=list)
    summary: str = ""
    elapsed_sec: float = 0.0


class ControlTrialReceipt(StrictModel):
    control_name: Literal["noop", "oracle", "replay", "known_wrong_probe", "valid_alt_probe"]
    expected_reward: int = Field(ge=0, le=1)
    actual_reward: int | None = None
    passed: bool
    separate_verifier: bool = True
    executed_tests: int = 0
    failed_tests: int = 0
    behavioral_failure_verified: bool = True
    mtimes_normalized: bool = True
    git_objects_scrubbed: bool = True
    egress_blocked: bool = True
    agent_sandbox_id: str | None = None
    verifier_sandbox_id: str | None = None
    wall_sec: float = 0.0
    diagnostic: str = ""


class GateReceipt(StrictModel):
    task_id: str
    bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    docker_image: str | None = None
    all_controls_passed: bool
    failure_stage: str | None = None
    failure_reason: str | None = None
    static_issues: list[str] = Field(default_factory=list)
    holdout_screen: HoldoutScreenResult
    partition_report: InformationPartitionReport
    parity_verdict: ParityVerdict | None = None
    controls: dict[str, ControlTrialReceipt] = Field(default_factory=dict)
    validated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class StructuralFeatures(StrictModel):
    oracle_diff_lines: int = Field(ge=0)
    files_touched: int = Field(ge=0)
    unique_cli_tools: int = Field(ge=0)
    verifier_assertions: int = Field(ge=0)
    workspace_file_count: int = Field(ge=0)


class SiblingCandidate(StrictModel):
    candidate_id: str
    parent_id: str
    generation: int = Field(default=1, ge=0)
    operator: str = "parent"
    track: TrackKind = "track1"
    instruction: str
    features: StructuralFeatures
    parent_features: StructuralFeatures | None = None
    gate_passed: bool = True
    partition_passed: bool = True
    k2_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    parent_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class RankedCandidate(StrictModel):
    candidate_id: str
    parent_id: str
    operator: str
    generation: int
    complexity_score: float
    quality_score: float
    joint_score: float
    selected_after_diversity: bool
    max_cosine_similarity_to_selected: float = 0.0
    rank: int = Field(ge=1)
    features: StructuralFeatures


class SolutionArtifact(StrictModel):
    """Location and digest of the learner submission used by the verifier."""

    ref: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class RolloutAttempt(StrictModel):
    task_id: str
    slot: int = Field(ge=0)
    stage: Literal["k2", "k8", "parent_k8"] = "k8"
    reward: float | None = None
    solved: bool = False
    valid: bool = True
    verified_grade: int | None = Field(default=None, strict=True, ge=0, le=1)
    trace_valid: bool | None = None
    trace_error: str | None = None
    solution: SolutionArtifact | None = None
    turns: int | None = Field(default=0, ge=0)
    tool_calls: int | None = Field(default=0, ge=0)
    generated_tokens: int | None = Field(default=0, ge=0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    error: str | None = None

    @model_validator(mode="after")
    def apply_verified_grade(self) -> RolloutAttempt:
        if self.trace_error:
            if self.trace_valid is True:
                raise ValueError("A rejected training trace cannot be marked valid")
            self.trace_valid = False
        if self.verified_grade is None:
            return self
        if self.error or not self.valid:
            raise ValueError(
                "A verified grade requires a valid verifier result. Use trace_error for capture failures."
            )
        if self.reward is not None and self.reward != self.verified_grade:
            raise ValueError("Reward disagrees with verified_grade")
        solved = self.verified_grade == 1
        if "solved" in self.model_fields_set and self.solved != solved:
            raise ValueError("Solved flag disagrees with verified_grade")
        self.reward = float(self.verified_grade)
        self.solved = solved
        # A verifier can grade a submission even when capture supplied no counters.
        for field in ("turns", "tool_calls", "generated_tokens"):
            if field not in self.model_fields_set:
                setattr(self, field, None)
        return self


class CalibrationTaskRecord(StrictModel):
    task_id: str
    parent_id: str | None = None
    arm: str = ""
    operator: str = ""
    promoted_to_k8: bool = False
    k2_valid: int = 0
    k2_solved: int = 0
    k2_pass_rate: float | None = None
    total_valid: int = 0
    total_solved: int = 0
    graded_with_valid_trace: int = 0
    graded_with_rejected_trace: int = 0
    pass_rate: float | None = None
    outcome: CanonicalRolloutOutcome = "insufficient"
    mean_turns: float | None = None
    mean_tool_calls: float | None = None
    mean_tokens: float | None = None
    parent_pass_rate: float | None = None
    delta_pass_rate: float | None = None
    hardened_directionally: bool | None = None


class CalibrationSummary(StrictModel):
    total_candidates: int
    screened_at_k2: int
    promoted_to_k8: int
    dropped_at_k2: int
    rollouts_executed: int
    naive_k8_rollouts: int
    rollout_savings_fraction: float
    mixed_count: int
    all_pass_count: int
    all_fail_count: int
    insufficient_count: int
    mixed_yield: float
    directional_hardening_rate: float | None = None
    records: list[CalibrationTaskRecord] = Field(default_factory=list)


class PipectlEvent(StrictModel):
    """Append-only event log record matching pipectl schema v1 (zero cost fields)."""

    v: Literal[1] = 1
    ts: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    campaign: str
    phase: PipectlPhase
    stage: str
    kind: PipectlEventKind
    actor: dict[str, str]
    job: dict[str, str] | None = None
    counts: dict[str, int] | None = None
    decision: str | None = None
    message: str | None = None
    refs: list[dict[str, str]] = Field(default_factory=list)
