"""Track 2 Operator Engine: Solution-First Recursive Worlds & SETA Control (`tasksmith evolve`).

Supports:
  - Control: `seta_increase_difficulty` (spec-first design -> bundle synthesis).
  - Treatment: `extend_dag_length` + `tighten_graded_constraint` (solution-first: extend executable
    `/workspace/` + `solution/` FIRST, execute inside isolated sandbox to observe exact ground-truth
    outputs and idempotency, then align `tests/`, `instruction.md`, and probes).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from tasksmith.gate import (
    HFSandboxBackend,
    LocalSubprocessBackend,
    SandboxBackend,
    local_shell_environment,
    resolve_bundle_workspace_dir,
    resolve_pinned_image,
    run_five_control_gate,
    scrub_git_and_normalize_mtimes,
)
from tasksmith.llm import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_FALLBACK,
    DEFAULT_REVIEWER_MODEL,
    RouterLLMClient,
    TrajectoryLogger,
)
from tasksmith.models import EvolutionEffort, GateReceipt
from tasksmith.operator_loader import format_contrastive_examples, load_operator_pack
from tasksmith.seed import HoldoutScreener


def _standardized_offline_pytest_sh() -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        "mkdir -p /logs/verifier\n"
        'echo "0" > /logs/verifier/reward.txt\n\n'
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1\n\n"
        'PYTEST_BIN="/opt/verifier_venv/bin/pytest"\n'
        'if [ ! -x "$PYTEST_BIN" ]; then\n'
        "  if command -v pytest >/dev/null 2>&1; then\n"
        '    PYTEST_BIN="$(command -v pytest)"\n'
        "  else\n"
        '    PYTEST_BIN=""\n'
        "  fi\n"
        "fi\n\n"
        'if [ -n "$PYTEST_BIN" ]; then\n'
        '  "$PYTEST_BIN" /tests/test_outputs.py -v --tb=short -p no:cacheprovider --junitxml=/logs/verifier/junit.xml\n'
        "  rc=$?\n"
        "else\n"
        "  python3 -I -m pytest /tests/test_outputs.py -v --tb=short -p no:cacheprovider --junitxml=/logs/verifier/junit.xml\n"
        "  rc=$?\n"
        "fi\n\n"
        'if [ "$rc" -eq 0 ]; then\n'
        '  echo "1" > /logs/verifier/reward.txt\n'
        "else\n"
        '  echo "0" > /logs/verifier/reward.txt\n'
        "fi\n"
        "exit 0\n"
    )


def _prepare_track2_child_base(
    parent_dir: Path,
    child_dir: Path,
    child_task_id: str,
    *,
    pinned_image_override: str | None = None,
) -> Path:
    """Copy a Track 2 Harbor bundle into `child_dir` in clean separate-verifier `hf-sandbox` format."""
    if child_dir.exists():
        shutil.rmtree(child_dir)
    shutil.copytree(
        parent_dir, child_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )

    pinned = pinned_image_override or resolve_pinned_image(parent_dir)
    if not pinned:
        raise ValueError(
            f"Track 2 parent {parent_dir} must specify or receive a sha256-pinned container image"
        )

    # Flatten `environment/workspace/*` -> `environment/*` and remove `environment/Dockerfile`
    # so Harbor uploads `environment/` directly into `/workspace` on `hf-sandbox`!
    env_dir = child_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    if (env_dir / "Dockerfile").is_file():
        (env_dir / "Dockerfile").unlink()
    if (env_dir / "workspace").is_dir():
        tmp = child_dir / "_ws_flat_tmp"
        shutil.move(str(env_dir / "workspace"), str(tmp))
        for item in tmp.iterdir():
            dest = env_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
        tmp.rmdir()

    # Standardize task.toml for Harbor separate-verifier execution on HF Sandbox:
    # always transfer `/workspace` (excluding bytecode/caches) so both `/workspace/outputs/`
    # deliverables and `/workspace/inputs/` non-mutation invariants are faithfully verified!
    old_toml = (
        tomllib.loads((child_dir / "task.toml").read_text(encoding="utf-8"))
        if (child_dir / "task.toml").is_file()
        else {}
    )
    meta = old_toml.get("metadata") or {}
    art_lines = [
        "[[artifacts]]",
        'source = "/workspace"',
        'exclude = ["__pycache__", "*.pyc", ".pytest_cache"]',
        "",
    ]

    cat = str(meta.get("category") or "terminal-workflow")
    lic = str(
        meta.get("license") or (meta.get("apex_gap") or {}).get("source_license") or "Apache-2.0"
    )
    new_toml = (
        'schema_version = "1.3"\n\n'
        "[task]\n"
        f'name = "tasksmith/{child_task_id}"\n\n'
        "[metadata]\n"
        'difficulty = "hard"\n'
        f"category = {json.dumps(cat)}\n"
        f"license = {json.dumps(lic)}\n"
        f"parent_task_id = {json.dumps(parent_dir.name)}\n\n"
        "[environment]\n"
        f"docker_image = {json.dumps(pinned)}\n"
        'workdir = "/workspace"\n'
        "cpus = 2\n"
        "memory_mb = 4096\n"
        'network_mode = "public"\n\n'
        "[agent]\n"
        "timeout_sec = 1800\n"
        'network_mode = "public"\n\n'
        "[verifier]\n"
        "timeout_sec = 300\n"
        'network_mode = "public"\n'
        'environment_mode = "separate"\n\n'
        "[verifier.environment]\n"
        'network_mode = "public"\n'
        "cpus = 2\n"
        "memory_mb = 4096\n\n" + "\n".join(art_lines)
    )
    (child_dir / "task.toml").write_text(new_toml, encoding="utf-8")

    # Standardize offline pytest test.sh so Track 2 evolved tests run cleanly via /tests/test_outputs.py
    (child_dir / "tests").mkdir(parents=True, exist_ok=True)
    test_sh = child_dir / "tests" / "test.sh"
    test_sh.write_text(_standardized_offline_pytest_sh(), encoding="utf-8")
    test_sh.chmod(0o755)
    return env_dir


def _snapshot_parent_context(parent_dir: Path, max_total_chars: int = 42_000) -> str:
    """Serialize readable text files from `parent_dir` as structured evidence for the LLM."""
    chunks: list[str] = []
    used = 0
    for p in sorted(parent_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
            continue
        rel = p.relative_to(parent_dir).as_posix()
        if p.suffix in {".pyc", ".png", ".jpg", ".gz", ".tar", ".whl"}:
            chunks.append(f"### {rel} (binary, {p.stat().st_size} bytes)")
            continue
        if p.suffix in {".xlsx", ".pdf", ".docx"}:
            chunks.append(
                f"### {rel} (office binary fixture, {p.stat().st_size} bytes — preserved in /workspace/)"
            )
            continue
        if p.stat().st_size > 32_000:
            txt = p.read_text(encoding="utf-8", errors="ignore")[:6000] + "\n...[truncated]..."
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        block = f"### {rel}\n```\n{txt.rstrip()}\n```"
        if used + len(block) > max_total_chars:
            chunks.append(f"### {rel} ({p.stat().st_size} bytes, omitted for context budget)")
            continue
        chunks.append(block)
        used += len(block)
    return "\n\n".join(chunks)


def observe_solution_in_sandbox(
    bundle_dir: Path,
    sandbox_backend: SandboxBackend,
) -> dict[str, Any]:
    """Execute `solution/solve.sh` TWICE (checking idempotency) inside an isolated sandbox and return observed outputs."""
    if isinstance(sandbox_backend, HFSandboxBackend):
        image = resolve_pinned_image(bundle_dir)
        assert image is not None
        toml_data = tomllib.loads((bundle_dir / "task.toml").read_text(encoding="utf-8"))
        with sandbox_backend.semaphore:
            sbx = None
            try:
                sbx = sandbox_backend._create_sandbox_with_retry(
                    image, "none", f"{bundle_dir.name[:22]}-obs"
                )
                sandbox_backend._stage_workspace(sbx, bundle_dir, toml_data)
                from tasksmith.gate import _pack_tar_gz

                sandbox_backend._upload_b64_tar(
                    sbx, _pack_tar_gz(bundle_dir / "solution"), "/solution"
                )
                sbx.run("chmod +x /solution/solve.sh", shell=True, check=False, timeout=15.0)

                snap_script = (
                    "import hashlib, json, pathlib\n"
                    "ws = pathlib.Path('/workspace')\n"
                    "out = {}\n"
                    "for p in sorted(ws.rglob('*')):\n"
                    "    if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':\n"
                    "        rel = p.relative_to(ws).as_posix()\n"
                    "        raw = p.read_bytes()\n"
                    "        preview = raw[:12000].decode('utf-8', 'ignore') if p.suffix in {'.json','.csv','.txt','.log','.md','.yaml','.yml','.jsonl','.tsv','.xml','.sql','.ini','.conf','.sh','.py'} else ''\n"
                    "        out[rel] = {'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'preview': preview}\n"
                    "print(json.dumps(out))\n"
                )
                sandbox_backend._write_remote_file(sbx, "/tmp/_obs.py", snap_script, mode="644")
                s0 = sbx.run("python3 /tmp/_obs.py", shell=True, check=False, timeout=30.0)
                state0 = (
                    json.loads(s0.stdout.strip().splitlines()[-1])
                    if (s0.exit_code == 0 and (s0.stdout or "").strip())
                    else {}
                )

                run1 = sbx.run(
                    "bash /solution/solve.sh",
                    shell=True,
                    cwd="/workspace",
                    check=False,
                    timeout=180.0,
                )
                s1 = sbx.run("python3 /tmp/_obs.py", shell=True, check=False, timeout=30.0)
                state1 = (
                    json.loads(s1.stdout.strip().splitlines()[-1])
                    if (s1.exit_code == 0 and (s1.stdout or "").strip())
                    else {}
                )

                # Run 2: Idempotency verification!
                run2 = sbx.run(
                    "bash /solution/solve.sh",
                    shell=True,
                    cwd="/workspace",
                    check=False,
                    timeout=180.0,
                )
                s2 = sbx.run("python3 /tmp/_obs.py", shell=True, check=False, timeout=30.0)
                state2 = (
                    json.loads(s2.stdout.strip().splitlines()[-1])
                    if (s2.exit_code == 0 and (s2.stdout or "").strip())
                    else {}
                )

                drifted = sorted(
                    k
                    for k in set(state1) | set(state2)
                    if state1.get(k, {}).get("sha256") != state2.get(k, {}).get("sha256")
                )
                changed_or_created = {
                    k: v
                    for k, v in sorted(state1.items())
                    if state0.get(k, {}).get("sha256") != v.get("sha256")
                }
                return {
                    "run1_rc": run1.exit_code,
                    "run1_stdout": (run1.stdout or "")[-1500:],
                    "run1_stderr": (run1.stderr or "")[-1500:],
                    "run2_rc": run2.exit_code,
                    "idempotent": (
                        run1.exit_code == 0 and run2.exit_code == 0 and len(drifted) == 0
                    ),
                    "non_idempotent_files": drifted,
                    "created_or_modified_files": changed_or_created,
                    "unchanged_starter_file_count": len(state0)
                    - len(set(state0) & set(changed_or_created)),
                }
            finally:
                sandbox_backend._delete_sandbox_safely(sbx)

    # LocalSubprocessBackend fallback for fast unit tests
    ws_src = resolve_bundle_workspace_dir(bundle_dir)
    with tempfile.TemporaryDirectory(prefix="ts-obs-") as tmp:
        ws_tmp = Path(tmp) / "workspace"
        sol_tmp = Path(tmp) / "solution"
        shutil.copytree(ws_src, ws_tmp)
        shutil.copytree(bundle_dir / "solution", sol_tmp)
        script = (sol_tmp / "solve.sh").read_text(encoding="utf-8")
        patched = script.replace("/workspace", ws_tmp.as_posix()).replace(
            "/solution", sol_tmp.as_posix()
        )
        run_sh = Path(tmp) / "_solve.sh"
        run_sh.write_text(patched, encoding="utf-8", newline="\n")
        interpreter = (
            sandbox_backend.python_executable
            if isinstance(sandbox_backend, LocalSubprocessBackend)
            else None
        )
        bash, env = local_shell_environment(Path(tmp), interpreter)

        def _snap() -> dict[str, Any]:
            import hashlib

            res: dict[str, Any] = {}
            for p in sorted(ws_tmp.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    raw = p.read_bytes()
                    res[p.relative_to(ws_tmp).as_posix()] = {
                        "size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "preview": raw[:12000].decode("utf-8", "ignore"),
                    }
            return res

        st0 = _snap()
        r1 = subprocess.run(
            [bash, run_sh.as_posix()],
            env=env,
            check=False,
            cwd=str(ws_tmp),
            capture_output=True,
            text=True,
            timeout=60,
        )
        st1 = _snap()
        r2 = subprocess.run(
            [bash, run_sh.as_posix()],
            env=env,
            check=False,
            cwd=str(ws_tmp),
            capture_output=True,
            text=True,
            timeout=60,
        )
        st2 = _snap()
        drifted = sorted(
            k
            for k in set(st1) | set(st2)
            if st1.get(k, {}).get("sha256") != st2.get(k, {}).get("sha256")
        )
        changed_or_created = {
            k: v for k, v in sorted(st1.items()) if st0.get(k, {}).get("sha256") != v.get("sha256")
        }
        return {
            "run1_rc": r1.returncode,
            "run1_stdout": r1.stdout[-1500:],
            "run1_stderr": r1.stderr[-1500:],
            "run2_rc": r2.returncode,
            "idempotent": (r1.returncode == 0 and r2.returncode == 0 and len(drifted) == 0),
            "non_idempotent_files": drifted,
            "created_or_modified_files": changed_or_created,
            "unchanged_starter_file_count": len(st0) - len(set(st0) & set(changed_or_created)),
        }


def _apply_track2_files(child_dir: Path, ws_dir: Path, files: dict[str, str]) -> None:
    """Write generated Track 2 files into `child_dir` while protecting `task.toml` and `tests/test.sh`."""
    for rel, body in files.items():
        if rel in {"task.toml", "environment/Dockerfile", "tests/test.sh"}:
            continue
        if rel.startswith("environment/workspace/"):
            sub = rel.removeprefix("environment/workspace/")
            dest = ws_dir / sub
        elif rel.startswith("workspace/"):
            sub = rel.removeprefix("workspace/")
            dest = ws_dir / sub
        elif rel.startswith("environment/"):
            sub = rel.removeprefix("environment/")
            dest = ws_dir / sub
        else:
            dest = child_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
        if dest.suffix == ".sh":
            dest.chmod(0o755)


def evolve_track2_bundle(
    parent_dir: Path,
    child_dir: Path,
    *,
    operator_name: str,
    llm_client: RouterLLMClient,
    sandbox_backend: SandboxBackend,
    author_model: str = DEFAULT_AUTHOR_MODEL,
    reviewer_model: str = DEFAULT_REVIEWER_MODEL,
    fallback_reviewer_model: str | None = DEFAULT_REVIEWER_FALLBACK,
    effort: EvolutionEffort = "high",
    pinned_image_override: str | None = None,
    screener: HoldoutScreener | None = None,
    operators_root: Path | None = None,
    max_repairs: int = 3,
    trajectory_path: Path | None = None,
) -> tuple[GateReceipt, dict[str, Any]]:
    """Run Track 2 complexity evolution (`seta_increase_difficulty` or `solution_first_dag_constraint`) + 5-control gate."""
    parent_dir = parent_dir.resolve()
    child_task_id = child_dir.name
    traj = TrajectoryLogger(
        trajectory_path or (child_dir.parent / "trajectories" / f"{child_task_id}.jsonl")
    )

    ws_dir = _prepare_track2_child_base(
        parent_dir,
        child_dir,
        child_task_id,
        pinned_image_override=pinned_image_override,
    )
    parent_snapshot = _snapshot_parent_context(parent_dir)

    # Read [[artifacts]] from child task.toml so prompts know exact deliverable path(s) transferred to separate verifier!
    child_toml = tomllib.loads((child_dir / "task.toml").read_text(encoding="utf-8"))
    artifact_paths = [
        a["source"]
        for a in (child_toml.get("artifacts") or [])
        if isinstance(a, dict) and a.get("source")
    ]

    observation: dict[str, Any] | None = None

    if operator_name == "seta_increase_difficulty":
        # Control Arm: Stock SETA spec-first `increase_difficulty` (draft_spec -> single-pass build)
        op_spec = load_operator_pack(
            "track2",
            "seta_increase_difficulty",
            operators_root=operators_root,
            effort=effort,
            screener=screener,
        )
        design_resp = llm_client.complete(
            model=author_model,
            messages=[
                {"role": "system", "content": op_spec.prompt_text},
                {
                    "role": "user",
                    "content": (
                        f"Parent Task ID: `{parent_dir.name}`\n"
                        f"Verifier collected artifact path(s): {json.dumps(artifact_paths)}\n\n"
                        f"## Parent Harbor Bundle Files\n{parent_snapshot}\n\n"
                        "Produce a concise `draft_spec.md` applying `INCREASE_DIFFICULTY`."
                    ),
                },
            ],
            max_tokens=8192,
            temperature=0.3,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_seta_design",
        )
        draft_spec = design_resp["content"]

        build_sys = (
            "You are a Harbor datapoint builder turning a `draft_spec.md` into an executable offline Harbor bundle.\n"
            "STRICT RULES:\n"
            "1. Emit ONLY `<<<FILE: rel/path>>> ... <<<END_FILE>>>` blocks.\n"
            "2. Place starter workspace files under `workspace/...` (mounted at `/workspace/...`).\n"
            f"3. IMPORTANT SEPARATE-VERIFIER RULE: Only {json.dumps(artifact_paths)} is transferred from the agent container to the separate verifier container! Put all deliverables inside {json.dumps(artifact_paths)}.\n"
            "4. `instruction.md` MUST be 90 to 165 words (hard gate: 80..180 words), colleague-handoff style, omitting internal `.py` module paths while putting any schemas/configs into `workspace/`.\n"
            "5. Emit `solution/solve.sh`, `tests/test_outputs.py` (>= 5 deterministic pytest functions, offline stdlib/preinstalled pkgs only, ZERO undocumented hidden literals!), `probes/known_wrong.sh` (incomplete/wrong solution scoring 0), and `probes/valid_alternative.sh` (distinct clean implementation scoring 1)."
        )
        build_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": build_sys},
                {
                    "role": "user",
                    "content": (
                        f"## Draft Spec\n{draft_spec[:12000]}\n\n"
                        f"## Parent Bundle Reference\n{parent_snapshot[:28000]}\n\n"
                        "Emit all modified/created bundle files using `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.2,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_seta_build",
        )
        _apply_track2_files(child_dir, ws_dir, build_files)
        sys_for_repair = build_sys

    else:
        # Treatment Arm: Solution-First Recursive Worlds (`extend_dag_length` + `tighten_graded_constraint`)
        op_dag = load_operator_pack(
            "track2",
            "extend_dag_length",
            operators_root=operators_root,
            effort=effort,
            screener=screener,
        )
        op_con = load_operator_pack(
            "track2",
            "tighten_graded_constraint",
            operators_root=operators_root,
            effort=effort,
            screener=screener,
        )
        examples_block = format_contrastive_examples([*op_dag.examples[:1], *op_con.examples[:1]])

        # STEP 1: Extend `/workspace/` + executable `solution/` FIRST!
        step1_sys = (
            f"{op_dag.prompt_text.strip()}\n\n{op_con.prompt_text.strip()}\n\n{examples_block}\n\n"
            "SOLUTION-FIRST STAGE 1 INSTRUCTIONS:\n"
            "Before writing `tests/` or finalizing `instruction.md`, design and emit ONLY:\n"
            "- Any NEW or MODIFIED starter files under `workspace/...` (do NOT re-emit unchanged parent files such as `apps.py` or binary `.xlsx`/`.pdf`/`.docx` fixtures — they are already copied into `/workspace/`!),\n"
            "- Complete, deterministic, IDEMPOTENT `solution/solve.sh` (and optional `solution/*.py` helper scripts) that solves BOTH the parent workflow AND the appended dependent downstream stage while respecting all tightened constraints.\n"
            f"- CRITICAL: Ensure all graded deliverables are written inside {json.dumps(artifact_paths)} (which is what the separate verifier receives) and run cleanly offline with zero network calls.\n"
            "OUTPUT FORMAT (STRICT — NO PROSE OUTSIDE BLOCKS):\n"
            "<<<FILE: workspace/path/to/file>>>\n"
            "<raw contents>\n"
            "<<<END_FILE>>>\n"
            "<<<FILE: solution/solve.sh>>>\n"
            "#!/bin/bash\nset -euo pipefail\n...\n"
            "<<<END_FILE>>>"
        )
        step1_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": step1_sys},
                {
                    "role": "user",
                    "content": (
                        f"Parent Task ID: `{parent_dir.name}` -> Child Task ID: `{child_task_id}`\n"
                        f"Separate-verifier artifact path(s): {json.dumps(artifact_paths)}\n\n"
                        f"## Parent Harbor Bundle\n{parent_snapshot}\n\n"
                        "Emit ONLY the new/modified `workspace/...` files and `solution/...` scripts wrapped in `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.2,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_step1_solution_first",
        )
        _apply_track2_files(child_dir, ws_dir, step1_files)
        scrub_git_and_normalize_mtimes(child_dir)

        # STEP 2: Execute `solution/solve.sh` inside isolated Sandbox & observe ground-truth outputs + idempotency!
        observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
        traj.log("track2_step2_sandbox_observation", observation)

        # If Step 1 solution failed or wasn't idempotent, run 1 immediate solution fix before test alignment!
        if observation["run1_rc"] != 0 or not observation["idempotent"]:
            fix_files = llm_client.complete_file_blocks(
                model=author_model,
                messages=[
                    {"role": "system", "content": step1_sys},
                    {
                        "role": "user",
                        "content": (
                            f"Your `solution/solve.sh` ran in the isolated container with:\n"
                            f"- run1_rc={observation['run1_rc']}, run2_rc={observation['run2_rc']}, idempotent={observation['idempotent']}\n"
                            f"- non_idempotent_files={observation['non_idempotent_files']}\n"
                            f"- stdout:\n{observation['run1_stdout']}\n- stderr:\n{observation['run1_stderr']}\n\n"
                            "Fix `solution/solve.sh` (and any `workspace/...` file if needed) so both runs exit 0 with identical deterministic outputs. "
                            "Emit ONLY `<<<FILE: ...>>>` blocks."
                        ),
                    },
                ],
                max_tokens=16384,
                temperature=0.1,
                extra_body={"reasoning_effort": "none"},
                trajectory=traj,
                stage_label="track2_step2_solution_fix",
            )
            _apply_track2_files(child_dir, ws_dir, fix_files)
            scrub_git_and_normalize_mtimes(child_dir)
            observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
            traj.log("track2_step2_sandbox_observation_post_fix", observation)

        # STEP 3: Align `tests/test_outputs.py`, `instruction.md`, and `probes/{known_wrong,valid_alternative}.sh` to observed execution!
        step3_sys = (
            f"{op_con.prompt_text.strip()}\n\n"
            "SOLUTION-FIRST STAGE 3 (ALIGN VERIFIER & INSTRUCTION TO OBSERVED EXECUTION):\n"
            "You are given the EXACT ground-truth files and values created/modified by running `solution/solve.sh` inside the sandbox.\n"
            "Emit `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks for:\n"
            "1. `instruction.md`: STRICTLY 95 to 155 words (hard gate: 80..180 words!), colleague-handoff style. "
            "Omit internal `.py` module paths discoverable in `/workspace/`, NEVER leak `# BUG` or solution steps, and put all detailed JSON field schemas / rounding / tie-break / quarantine codes into a `/workspace/` spec/policy file (e.g. `workspace/inputs/SPEC.md` or `policy.json`) so `instruction.md` stays concise while `instruction.md` UNION `/workspace/` 100% determines every tested detail!\n"
            "2. `tests/test_outputs.py`: >= 6 deterministic `def test_*():` functions verifying:\n"
            "   - EXACT ground-truth values, exact record sets/counts (never loose subset checks!), and per-entity allocations directly from the Observed Ground-Truth Sandbox Outputs,\n"
            "   - Adversarial/malformed record quarantine & quantitative conservation invariants,\n"
            "   - Protected-state / non-mutation of `/workspace/inputs/` and absence of duplicate output records.\n"
            "   - CRITICAL SEPARATE-VERIFIER RULE: `/solution/` DOES NOT EXIST inside the verifier container! NEVER reference `/solution/` in `tests/test_outputs.py` (unless testing an agent-delivered CLI in `/workspace/`).\n"
            "3. `probes/known_wrong.sh`: `#!/bin/bash\\nset -euo pipefail` script producing a plausible partial/naive output (e.g. omitting downstream stage or violating tightened constraint) that MUST FAIL `tests/test_outputs.py` (reward 0).\n"
            "4. `probes/valid_alternative.sh`: `#!/bin/bash\\nset -euo pipefail` script computing the valid deliverables via an independent Python/shell implementation (NEVER invoking `/solution/`) that MUST PASS `tests/test_outputs.py` (reward 1)."
        )
        obs_json = json.dumps(observation, indent=2)[:28000]
        cur_sol = (child_dir / "solution" / "solve.sh").read_text(
            encoding="utf-8", errors="ignore"
        )[:8000]
        step3_files = llm_client.complete_file_blocks(
            model=author_model,
            messages=[
                {"role": "system", "content": step3_sys},
                {
                    "role": "user",
                    "content": (
                        f"Task ID: `{child_task_id}`\n"
                        f"Separate-verifier artifact path(s): {json.dumps(artifact_paths)}\n\n"
                        f"## Executed `solution/solve.sh`\n```bash\n{cur_sol}\n```\n\n"
                        f"## Observed Ground-Truth Sandbox State After `solve.sh`\n```json\n{obs_json}\n```\n\n"
                        "Emit `instruction.md`, `tests/test_outputs.py`, `probes/known_wrong.sh`, and `probes/valid_alternative.sh` (plus any `/workspace/` schema docs if needed) now."
                    ),
                },
            ],
            max_tokens=16384,
            temperature=0.15,
            extra_body={"reasoning_effort": "none"},
            trajectory=traj,
            stage_label="track2_step3_align_tests_and_spec",
        )
        _apply_track2_files(child_dir, ws_dir, step3_files)
        sys_for_repair = step3_sys

    # Gate + Bounded Closed-Loop Repair
    last_receipt: GateReceipt | None = None
    for repair_round in range(0, max_repairs + 1):
        scrub_git_and_normalize_mtimes(child_dir)
        last_receipt = run_five_control_gate(
            child_dir,
            sandbox_backend=sandbox_backend,
            llm_client=llm_client,
            author_model=author_model,
            reviewer_model=reviewer_model,
            fallback_reviewer_model=fallback_reviewer_model,
            screener=screener,
            trajectory=traj,
        )
        if last_receipt.all_controls_passed or repair_round >= max_repairs:
            break

        # Snapshot current text files for targeted repair
        snap_parts: list[str] = []
        for p in sorted(child_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(child_dir).as_posix()
            if (
                rel in {"task.toml", "tests/test.sh"}
                or p.suffix in {".xlsx", ".pdf", ".docx", ".pyc"}
                or p.stat().st_size > 28_000
            ):
                continue
            if rel.startswith("environment/"):
                rel_out = "workspace/" + rel.removeprefix("environment/")
            else:
                rel_out = rel
            snap_parts.append(
                f"<<<FILE: {rel_out}>>>\n{p.read_text(encoding='utf-8', errors='ignore').rstrip()}\n<<<END_FILE>>>"
            )

        obs_block = (
            f"\n\nOBSERVED GROUND-TRUTH SANDBOX OUTPUTS FROM `solution/solve.sh`:\n```json\n{json.dumps(observation, indent=2)[:20000]}\n```"
            if observation is not None
            else ""
        )
        repair_prompt = (
            f"Your Track 2 Harbor bundle `{child_task_id}` FAILED the 5-control + cross-family parity gate at stage "
            f"`{last_receipt.failure_stage}` (round {repair_round + 1}/{max_repairs}).\n\n"
            f"EXACT DIAGNOSTIC:\n{last_receipt.failure_reason}\n\n"
            "Fix the root cause cleanly while preserving:\n"
            f"- `instruction.md` strictly 95..155 words (current words={last_receipt.partition_report.word_count}), zero internal `.py` module paths, zero `# BUG` hints (move verbose schemas/rules into `workspace/...`!).\n"
            "- 100% spec-to-test parity (`instruction.md` UNION `/workspace/` determines every tested key/path/rule; exact set/dict/value assertions with zero shortcuts; NEVER reference `/solution/` inside `tests/`).\n"
            "- `No-Op = 0`, `Oracle = 1`, `Replay = 1`, `Known-Wrong Probe = 0` (syntax-valid behavioral failure), `Valid-Alternative Probe = 1`.\n"
            "Return ONLY the modified `<<<FILE: ...>>> ... <<<END_FILE>>>` blocks."
            + obs_block
            + "\n\nCURRENT BUNDLE FILES:\n"
            + "\n\n".join(snap_parts)[:52000]
        )
        try:
            rep_files = llm_client.complete_file_blocks(
                model=author_model,
                messages=[
                    {"role": "system", "content": sys_for_repair},
                    {"role": "user", "content": repair_prompt},
                ],
                max_tokens=16384,
                temperature=0.1,
                extra_body={"reasoning_effort": "none"},
                trajectory=traj,
                stage_label=f"track2_repair_r{repair_round + 1}",
            )
            _apply_track2_files(child_dir, ws_dir, rep_files)
            # If solution/ was modified during Track 2 Treatment repair, refresh sandbox observation!
            if observation is not None and any(k.startswith("solution/") for k in rep_files):
                scrub_git_and_normalize_mtimes(child_dir)
                observation = observe_solution_in_sandbox(child_dir, sandbox_backend)
        except ValueError:
            break

    assert last_receipt is not None
    meta = {
        "parent_id": parent_dir.name,
        "child_id": child_task_id,
        "track": "track2",
        "operator": operator_name,
        "solution_first_observed": observation is not None,
        "solution_idempotent": observation.get("idempotent") if observation else None,
        "repair_rounds_used": repair_round,
    }
    return last_receipt, meta
