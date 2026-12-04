"""Information Partition Rule checker (`instruction.md` U `/workspace/` vs `tests/`).

Enforces:
1. Concise colleague-handoff length (`min_words=80 .. max_words=180` by default).
2. Zero solution-leak markers (`# BUG`, `# TODO: fix`, `Hint:`, etc.).
3. Omission of internal workspace source paths (`pkg/submod.py`) and multi-hop call chains
   (`foo() -> bar() -> baz()`) from `instruction.md` when those files are discoverable in `/workspace/`.
4. Zero undocumented test literals: key filenames, CLI flags, and JSON dict keys asserted in
   `tests/` must appear in `instruction.md` U `/workspace/`.
"""

from __future__ import annotations

import ast
import contextlib
import re
from pathlib import Path

from tasksmith.models import InformationPartitionReport

_CALL_CHAIN_RE = re.compile(
    r"\b[A-Za-z_]\w*\s*(?:\(\))?\s*->\s*[A-Za-z_]\w*\s*(?:\(\))?\s*->\s*[A-Za-z_]\w*"
)
_HINT_RE = re.compile(r"(?im)(?:^\s*#\s*(?:BUG|FIXME|SOLUTION)\b|\bHINT\s*:|\bTODO\s*:\s*fix\b)")
_CLI_FLAG_RE = re.compile(r"^--[a-z0-9][a-z0-9-]{2,}$")
_OUTPUT_PATH_RE = re.compile(r"^/(?:workspace|app|results|var|etc|opt)/[A-Za-z0-9_./-]+$")

# Common boilerplate literals in pytest / runner harnesses that are NOT task-specific hidden contracts
_IGNORED_TEST_LITERALS = {
    "/workspace",
    "/workspace/outputs",
    "/tests",
    "/tests/test_outputs.py",
    "/logs/verifier",
    "/logs/verifier/reward.txt",
    "/logs/verifier/junit.xml",
    "/logs/verifier/metrics.json",
    "/logs/verifier/ctrf.json",
    "/logs/verifier/details.json",
    "--tb=short",
    "--junitxml",
    "--ctrf",
}


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _collect_workspace_inventory(workspace_dir: Path) -> tuple[list[str], str]:
    """Return relative file paths in `/workspace/` and concatenated text of readable text files."""
    if not workspace_dir.is_dir():
        return [], ""
    rel_paths: list[str] = []
    chunks: list[str] = []
    for p in sorted(workspace_dir.rglob("*")):
        if (
            not p.is_file()
            or "__pycache__" in p.parts
            or p.suffix in {".pyc", ".png", ".jpg", ".pdf", ".xlsx", ".docx", ".whl", ".gz"}
        ):
            if p.is_file() and "__pycache__" not in p.parts:
                rel_paths.append(p.relative_to(workspace_dir).as_posix())
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        rel_paths.append(rel)
        if p.stat().st_size <= 256_000:
            with contextlib.suppress(OSError):
                chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
    return rel_paths, "\n".join(rel_paths) + "\n" + "\n".join(chunks)


def _extract_contract_literals_from_pytest(py_source: str) -> set[str]:
    """Extract candidate CLI flags and explicit output file paths asserted in a pytest module."""
    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return set()

    candidates: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            if val in _IGNORED_TEST_LITERALS:
                continue
            if _CLI_FLAG_RE.match(val) or (_OUTPUT_PATH_RE.match(val) and "." in Path(val).name):
                candidates.add(val)
    return candidates


def audit_information_partition(
    instruction: str,
    workspace_dir: Path,
    tests_dir: Path | None = None,
    *,
    min_words: int = 80,
    max_words: int = 180,
    check_internal_paths: bool = True,
) -> InformationPartitionReport:
    """Audit `instruction.md`, `/workspace/`, and `tests/` against the Information Partition Rule."""
    wc = count_words(instruction)
    issues: list[str] = []
    if wc < min_words:
        issues.append(
            f"instruction.md too short ({wc} words < {min_words}); provide clear handoff context"
        )
    if wc > max_words:
        issues.append(
            f"instruction.md too verbose ({wc} words > {max_words}); relocate raw logs/schemas into /workspace/"
        )

    ws_files, ws_corpus = _collect_workspace_inventory(workspace_dir)

    # Check internal source module path leakage in instruction.md (e.g., `sqlparse/keywords.py` or `pkg/sub/foo.py`)
    # Note: top-level deliverable/input dirs (`/workspace/inputs/apps.py`, `/workspace/outputs/...`, CLI scripts) are allowed.
    leaked_paths: list[str] = []
    if check_internal_paths:
        for rel in ws_files:
            if not rel.endswith((".py", ".go", ".rs", ".ts", ".js")):
                continue
            if rel.startswith(("inputs/", "context/", "bin/", "scripts/")):
                continue
            # Internal package implementation file (has directory nesting like `pkg/mod.py` or `source/pkg/mod.py`)
            cleaned = rel.removeprefix("source/")
            if (
                "/" in cleaned
                and not cleaned.endswith(("__main__.py", "cli.py", "apps.py"))
                and cleaned in instruction
            ):
                leaked_paths.append(cleaned)

    if leaked_paths:
        issues.append(
            f"instruction.md leaks internal implementation file paths discoverable in /workspace/: {leaked_paths}"
        )

    leaked_chains = [m.group(0) for m in _CALL_CHAIN_RE.finditer(instruction or "")]
    if leaked_chains:
        issues.append(f"instruction.md leaks internal call chains: {leaked_chains}")

    hints = [m.group(0).strip() for m in _HINT_RE.finditer(instruction or "")]
    if hints:
        issues.append(f"instruction.md contains solution/hint markers: {hints}")

    undocumented: list[str] = []
    if tests_dir is not None and tests_dir.is_dir():
        observable_universe = (instruction or "") + "\n" + ws_corpus
        observable_low = observable_universe.lower()
        test_py = tests_dir / "test_outputs.py"
        if test_py.is_file():
            lits = _extract_contract_literals_from_pytest(
                test_py.read_text(encoding="utf-8", errors="ignore")
            )
            for lit in sorted(lits):
                # Check full literal or its basename (e.g. `report.json` for `/workspace/report.json`)
                bname = Path(lit).name.lower()
                if lit.lower() not in observable_low and (
                    not lit.startswith("/") or bname not in observable_low
                ):
                    undocumented.append(lit)
        if undocumented:
            issues.append(
                f"tests/test_outputs.py asserts literals absent from instruction.md U /workspace/: {undocumented}"
            )

    return InformationPartitionReport(
        passed=len(issues) == 0,
        word_count=wc,
        min_words=min_words,
        max_words=max_words,
        leaked_internal_paths=leaked_paths,
        leaked_call_chains=leaked_chains,
        hint_markers=hints,
        undocumented_test_literals=undocumented,
        issues=issues,
    )
