"""Command-line interface for standalone `tasksmith` (`seed`, `evolve`, `generate`, `gate`, `rank`, `calibrate`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tasksmith import __version__
from tasksmith.calibrate import evaluate_k2_screen_efficiency, run_two_stage_calibration
from tasksmith.gate import (
    HFSandboxBackend,
    LocalSubprocessBackend,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
)
from tasksmith.llm import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_HF_ROUTER_URL,
    DEFAULT_REVIEWER_FALLBACK,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
    load_secret,
)
from tasksmith.models import RolloutAttempt, SiblingCandidate
from tasksmith.pipectl_events import PipectlEventWriter
from tasksmith.rank import DeitaFiltering, extract_structural_features
from tasksmith.seed import HoldoutScreener, seed_from_harbor_bundle, seed_from_record
from tasksmith.track1 import evolve_track1_bundle
from tasksmith.track2 import evolve_track2_bundle


def _cmd_seed(args: argparse.Namespace) -> int:
    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else HoldoutScreener()
    inp = Path(args.input)

    envelopes = []
    if inp.is_dir() and (inp / "task.toml").is_file():
        envelopes.append(seed_from_harbor_bundle(inp))
    elif inp.is_dir():
        for td in sorted(inp.glob("*/task.toml")):
            envelopes.append(seed_from_harbor_bundle(td.parent))
    elif inp.suffix == ".jsonl":
        for line in inp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                envelopes.append(seed_from_record(json.loads(line)))
    else:
        data = json.loads(inp.read_text(encoding="utf-8"))
        if isinstance(data, list):
            envelopes.extend(seed_from_record(r) for r in data)
        else:
            envelopes.append(seed_from_record(data))

    results: list[dict[str, Any]] = []
    all_passed = True
    for env in envelopes:
        screen = screener.screen_envelope(env)
        if not screen.passed:
            all_passed = False
        results.append({"envelope": env.model_dump(), "holdout_screen": screen.model_dump()})

    out_txt = json.dumps(results if len(results) != 1 else results[0], indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0 if all_passed else 1


def _make_sandbox_backend(args: argparse.Namespace):
    if args.backend == "local":
        return LocalSubprocessBackend(python_executable=sys.executable)
    token = load_secret("HF_SANDBOX_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",))
    return HFSandboxBackend(
        sandbox_token=token,
        namespace=args.namespace,
        flavor=args.sandbox_flavor,
        max_concurrent_sandboxes=args.concurrency,
    )


def _cmd_evolve(args: argparse.Namespace) -> int:
    if args.ablation_count is not None and (
        args.track != "track1" or args.operator != "subgraph_ablation" or args.ablation_count < 1
    ):
        raise SystemExit(
            "--ablation-count requires Track 1 subgraph_ablation and a positive integer"
        )
    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else None
    inf_token = load_secret(
        "HF_INFERENCE_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",)
    )
    llm = RouterLLMClient(token=inf_token, endpoint_url=args.router_url)
    sbx = _make_sandbox_backend(args)

    parent_dir = Path(args.parent).resolve()
    child_dir = Path(args.output).resolve()

    if screener is not None:
        parent_screen = screener.screen_bundle(parent_dir)
        if not parent_screen.passed:
            raise SystemExit(f"Parent bundle failed holdout screen: {parent_screen.violations}")

    writer = (
        PipectlEventWriter(Path(args.events_dir), campaign=args.campaign)
        if args.events_dir
        else None
    )
    if writer:
        writer.stage_started("generation", f"{args.track}/{args.operator}", total=1)

    if args.track == "track1":
        receipt, meta = evolve_track1_bundle(
            parent_dir,
            child_dir,
            operator_name=args.operator,
            llm_client=llm,
            sandbox_backend=sbx,
            author_model=args.author_model,
            reviewer_model=args.reviewer_model,
            fallback_reviewer_model=args.reviewer_fallback,
            effort=args.effort,
            ablation_count=args.ablation_count,
            screener=screener,
            max_repairs=args.max_repairs,
        )
    else:
        receipt, meta = evolve_track2_bundle(
            parent_dir,
            child_dir,
            operator_name=args.operator,
            llm_client=llm,
            sandbox_backend=sbx,
            author_model=args.author_model,
            reviewer_model=args.reviewer_model,
            fallback_reviewer_model=args.reviewer_fallback,
            effort=args.effort,
            pinned_image_override=args.pinned_image,
            screener=screener,
            max_repairs=args.max_repairs,
        )

    if writer:
        writer.stage_finished(
            "generation",
            f"{args.track}/{args.operator}",
            done=1 if receipt.all_controls_passed else 0,
            total=1,
            status="ok" if receipt.all_controls_passed else "failed",
            refs=[child_dir],
        )

    out_payload = {"gate_receipt": receipt.model_dump(), "evolution_metadata": meta}
    if args.receipt_out:
        Path(args.receipt_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt_out).write_text(
            json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(out_payload, indent=2))
    return 0 if receipt.all_controls_passed else 1


def _cmd_gate(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle).resolve()
    if args.normalize_first:
        scrub_git_and_normalize_mtimes(bundle_dir)

    screener = HoldoutScreener.from_manifests(args.holdout) if args.holdout else None
    sbx = _make_sandbox_backend(args)

    llm: RouterLLMClient | None = None
    if not args.skip_parity_judge:
        inf_token = load_secret(
            "HF_INFERENCE_TOKEN", env_file=args.env_file, fallback_keys=("HF_TOKEN",)
        )
        llm = RouterLLMClient(token=inf_token, endpoint_url=args.router_url)

    traj = TrajectoryLogger(Path(args.trajectory)) if args.trajectory else None
    receipt = run_five_control_gate(
        bundle_dir,
        sandbox_backend=sbx,
        llm_client=llm,
        author_model=args.author_model,
        reviewer_model=args.reviewer_model,
        fallback_reviewer_model=args.reviewer_fallback,
        screener=screener,
        trajectory=traj,
    )
    text = json.dumps(receipt.model_dump(), indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0 if receipt.all_controls_passed else 1


def _cmd_rank(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    candidates: list[SiblingCandidate] = []
    if inp.is_dir():
        for td in sorted(inp.glob("*/task.toml")):
            bdir = td.parent
            feats = extract_structural_features(bdir)
            inst = (
                (bdir / "instruction.md").read_text(encoding="utf-8")
                if (bdir / "instruction.md").is_file()
                else ""
            )
            candidates.append(
                SiblingCandidate(
                    candidate_id=bdir.name,
                    parent_id=bdir.name,
                    instruction=inst,
                    features=feats,
                )
            )
    else:
        for line in inp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                candidates.append(SiblingCandidate.model_validate_json(line))

    ranker = DeitaFiltering(max_cosine_similarity=args.max_cosine_sim, top_k=args.top_k)
    ranked = ranker.rank_and_filter(candidates)
    out_txt = json.dumps([r.model_dump() for r in ranked], indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0


def _write_solution_index(path: Path, slots: dict[str, dict[int, RolloutAttempt]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "solutions.jsonl"
        with staged.open("w", encoding="utf-8") as index:
            for tid in sorted(slots):
                for _, attempt in sorted(slots[tid].items()):
                    if attempt.valid and attempt.solved:
                        fields = {"task_id", "slot", "reward", "trace_valid", "solution"}
                        index.write(attempt.model_dump_json(include=fields) + "\n")
        staged.replace(path)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Replay or evaluate K=2 -> K=8 calibration over an attempts JSONL file."""
    from tasksmith.calibrate import index_rollout_slots

    attempts_path = Path(args.attempts)
    by_task: dict[str, list[RolloutAttempt]] = {}
    for line in attempts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        att = RolloutAttempt.model_validate_json(line)
        by_task.setdefault(att.task_id, []).append(att)

    slots = {tid: index_rollout_slots(tid, attempts) for tid, attempts in by_task.items()}

    def _replay_rollout(tid: str, slot: int, stage: str) -> RolloutAttempt:
        if attempt := slots[tid].get(slot):
            return attempt.model_copy(update={"stage": stage})
        return RolloutAttempt(task_id=tid, slot=slot, stage=stage, valid=False, solved=False)  # type: ignore[arg-type]

    writer = (
        PipectlEventWriter(Path(args.events_dir), campaign=args.campaign)
        if args.events_dir
        else None
    )
    summary, replayed = run_two_stage_calibration(
        sorted(by_task.keys()),
        _replay_rollout,
        k_screen=args.k_screen,
        k_full=args.k_full,
        promote_budget=args.promote_budget,
        event_writer=writer,
    )
    efficiency = evaluate_k2_screen_efficiency(
        by_task,
        k_screen=args.k_screen,
        k_full=args.k_full,
        promoted_tasks={r.task_id for r in summary.records if r.promoted_to_k8},
    )
    # Missing receipts are callbacks in the policy replay but are not executed draws.
    observed = sum(a.slot in slots[tid] for tid, attempts in replayed.items() for a in attempts)
    summary = summary.model_copy(update={"rollouts_executed": observed})
    payload = {"summary": summary.model_dump(), "k2_screen_efficiency": efficiency}
    if args.solutions_output:
        solution_path = Path(args.solutions_output)
        if solution_path.resolve() == attempts_path.resolve() or (
            args.output and solution_path.resolve() == Path(args.output).resolve()
        ):
            raise ValueError("Use a separate file for the solution index")
        _write_solution_index(solution_path, slots)
    out_txt = json.dumps(payload, indent=2) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out_txt, encoding="utf-8")
    else:
        sys.stdout.write(out_txt)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tasksmith",
        description="Seed intake, two-track complexity evolution, cross-family parity gate, and K=2->K=8 RL calibration.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    # 1. seed
    p_seed = sub.add_parser(
        "seed", help="Ingest seeds/bundles into SeedEnvelope and run holdout screening"
    )
    p_seed.add_argument("input", help="Harbor bundle dir, dir of bundles, or JSON/JSONL seed spec")
    p_seed.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Holdout manifest JSON/JSONL path (repeatable)",
    )
    p_seed.add_argument("--output", "-o", default=None, help="Output JSON path")
    p_seed.set_defaults(func=_cmd_seed)

    # 2. evolve / generate (shared implementation)
    for alias in ("evolve", "generate"):
        p_ev = sub.add_parser(
            alias, help="Run Track 1 or Track 2 complexity evolution + 5-control parity gate"
        )
        p_ev.add_argument("--track", choices=("track1", "track2"), required=True)
        p_ev.add_argument(
            "--operator",
            required=True,
            help="Operator pack name (e.g. subgraph_ablation, solution_first)",
        )
        p_ev.add_argument("--parent", required=True, help="Parent Harbor bundle path")
        p_ev.add_argument("--output", "-o", required=True, help="Output child Harbor bundle path")
        p_ev.add_argument("--effort", choices=("low", "medium", "high"), default="high")
        p_ev.add_argument(
            "--ablation-count",
            type=int,
            help="Require exactly this many additional verifier-tested symbols",
        )
        p_ev.add_argument("--author-model", default=DEFAULT_AUTHOR_MODEL)
        p_ev.add_argument("--reviewer-model", default=DEFAULT_REVIEWER_MODEL)
        p_ev.add_argument("--reviewer-fallback", default=DEFAULT_REVIEWER_FALLBACK)
        p_ev.add_argument("--router-url", default=DEFAULT_HF_ROUTER_URL)
        p_ev.add_argument("--env-file", default=None)
        p_ev.add_argument("--backend", choices=("hf-sandbox", "local"), default="hf-sandbox")
        p_ev.add_argument("--namespace", default=None)
        p_ev.add_argument("--sandbox-flavor", default="cpu-basic")
        p_ev.add_argument("--concurrency", type=int, default=3)
        p_ev.add_argument("--max-repairs", type=int, default=3)
        p_ev.add_argument(
            "--pinned-image", default=None, help="Override sha256-pinned image for Track 2"
        )
        p_ev.add_argument("--holdout", action="append", default=[])
        p_ev.add_argument("--events-dir", default=None, help="Optional pipectl events directory")
        p_ev.add_argument("--campaign", default="tasksmith")
        p_ev.add_argument("--receipt-out", default=None)
        p_ev.set_defaults(func=_cmd_evolve)

    # 3. gate
    p_gate = sub.add_parser(
        "gate", help="Run 5-control separate-verifier sandbox gate + cross-family parity judge"
    )
    p_gate.add_argument("bundle", help="Harbor task bundle directory")
    p_gate.add_argument("--backend", choices=("hf-sandbox", "local"), default="hf-sandbox")
    p_gate.add_argument("--namespace", default=None)
    p_gate.add_argument("--sandbox-flavor", default="cpu-basic")
    p_gate.add_argument("--concurrency", type=int, default=3)
    p_gate.add_argument("--author-model", default=DEFAULT_AUTHOR_MODEL)
    p_gate.add_argument("--reviewer-model", default=DEFAULT_REVIEWER_MODEL)
    p_gate.add_argument("--reviewer-fallback", default=DEFAULT_REVIEWER_FALLBACK)
    p_gate.add_argument("--router-url", default=DEFAULT_HF_ROUTER_URL)
    p_gate.add_argument("--env-file", default=None)
    p_gate.add_argument("--skip-parity-judge", action="store_true")
    p_gate.add_argument("--normalize-first", action="store_true")
    p_gate.add_argument("--holdout", action="append", default=[])
    p_gate.add_argument("--trajectory", default=None)
    p_gate.add_argument("--output", "-o", default=None)
    p_gate.set_defaults(func=_cmd_gate)

    # 4. rank
    p_rank = sub.add_parser(
        "rank", help="Rank sibling candidates with Deita Complexity x Quality + cosine filter"
    )
    p_rank.add_argument("input", help="Directory of Harbor bundles or JSONL of SiblingCandidate")
    p_rank.add_argument("--max-cosine-sim", type=float, default=0.85)
    p_rank.add_argument("--top-k", type=int, default=None)
    p_rank.add_argument("--output", "-o", default=None)
    p_rank.set_defaults(func=_cmd_rank)

    # 5. calibrate
    p_cal = sub.add_parser(
        "calibrate", help="Run sequential K=2 -> K=8 calibration over rollout attempts"
    )
    p_cal.add_argument("--attempts", required=True, help="JSONL file of RolloutAttempt records")
    p_cal.add_argument(
        "--solutions-output", help="Write an index of all observed correct solutions to JSONL"
    )
    p_cal.add_argument("--k-screen", type=int, default=2)
    p_cal.add_argument("--k-full", type=int, default=8)
    p_cal.add_argument("--promote-budget", type=int, default=None)
    p_cal.add_argument("--events-dir", default=None)
    p_cal.add_argument("--campaign", default="tasksmith")
    p_cal.add_argument("--output", "-o", default=None)
    p_cal.set_defaults(func=_cmd_calibrate)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
