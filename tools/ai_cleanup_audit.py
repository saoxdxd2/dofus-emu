"""Static cleanup audit: analyse -> plan -> fix -> re-analyse.

A small, dependency-free companion to ``tools/repo_clean.py``.  It looks for
the classes of rot that pile up in a long-lived Python tree and that a test
suite does not catch:

* unused imports (dead weight, and often a sign of a refactor half-done)
* duplicated function bodies (copy-paste logic that drifts apart)
* stale path literals left behind after a directory moved
* TODO/FIXME markers and very long functions (review queue, never auto-fixed)

The fix stage is deliberately conservative: it only removes unused import
bindings from single-line imports without comments, and it always re-runs the
analysis afterwards so the caller can see the delta.  Everything else is
reported for a human (or an agent) to act on.

Usage::

    python tools/ai_cleanup_audit.py                 # analyse + plan
    python tools/ai_cleanup_audit.py --json          # machine readable
    python tools/ai_cleanup_audit.py --fix --paths dofus-network/agent/foo.py
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DIRS = (
    "dofus-network/agent",
    "dofus-network/ai",
    "dofus-network/tools",
    "tools",
    "scripts",
)
SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "archive", "dist",
    "obj", "bin", "runtimes", "kaggle", "models", "asset_cache", "publish",
}
SKIP_FILE_RE = re.compile(r"^(regression|test_)")
STALE_PATTERNS = (
    re.compile("kaggle" + "/" + "toolkit"),
    re.compile(r"agent/\.\./agent"),
)
MARKER_RE = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
LONG_FUNCTION_LINES = 140


def _iter_python_files(root: Path, paths: Sequence[str]) -> List[Path]:
    found: List[Path] = []
    if paths:
        for raw in paths:
            p = Path(raw)
            if not p.is_absolute():
                p = root / p
            if p.is_dir():
                candidates = p.rglob("*.py")
            elif p.is_file():
                candidates = [p]
            else:
                continue
            for path in candidates:
                if path.is_file() and path.suffix == ".py":
                    found.append(path)
        return sorted(set(found))
    for rel in DEFAULT_DIRS:
        base = root / rel
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if SKIP_FILE_RE.match(path.name):
                continue
            found.append(path)
    return sorted(set(found))


def _bound_import_names(node: ast.Import | ast.ImportFrom) -> List[Tuple[str, str]]:
    """(bound_name, source_module) pairs for one import statement."""
    pairs: List[Tuple[str, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            pairs.append((bound, alias.name))
    else:
        if node.module == "__future__":
            return pairs
        for alias in node.names:
            if alias.name == "*":
                continue
            pairs.append((alias.asname or alias.name, node.module or ""))
    return pairs


def _used_names(tree: ast.AST) -> set:
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            pass
    return used


def _import_line_has_noqa(lines: List[str], node: ast.AST) -> bool:
    start = getattr(node, "lineno", 0) - 1
    end = getattr(node, "end_lineno", start + 1)
    for line in lines[start:end]:
        if "noqa" in line.lower():
            return True
    return False


def _unused_imports(path: Path, tree: ast.AST) -> List[Dict[str, Any]]:
    # `__init__.py` files are re-export surfaces: a name imported there is used
    # by consumers even when the module body never mentions it.
    if path.name == "__init__.py":
        return []
    used = _used_names(tree)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    findings: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if _import_line_has_noqa(lines, node):
            continue
        unused = []
        for bound, module in _bound_import_names(node):
            if bound not in used:
                unused.append({"name": bound, "module": module})
        if not unused:
            continue
        findings.append({
            "kind": "unused_import",
            "path": str(path),
            "line": getattr(node, "lineno", 0),
            "end_line": getattr(node, "end_lineno", getattr(node, "lineno", 0)),
            "names": unused,
            "single_line": getattr(node, "lineno", 0) == getattr(node, "end_lineno", 0),
        })
    return findings


def _normalized_body(node: ast.AST) -> Optional[str]:
    body = getattr(node, "body", None)
    if not body or len(body) < 4:
        return None
    dumped = ast.dump(ast.Module(body=body, type_ignores=[]), annotate_fields=True, include_attributes=False)
    return hashlib.sha1(dumped.encode("utf-8")).hexdigest()


def _duplicate_functions(path: Path, tree: ast.AST) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            digest = _normalized_body(node)
            if digest is None:
                continue
            seen[digest].append((node.name, node.lineno))
    for digest, entries in seen.items():
        if len(entries) > 1:
            out.append({
                "kind": "duplicate_function",
                "path": str(path),
                "line": entries[0][1],
                "names": [name for name, _ in entries],
                "lines": [line for _, line in entries],
            })
    return out


def _long_functions(path: Path, tree: ast.AST) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            span = (getattr(node, "end_lineno", node.lineno) or node.lineno) - node.lineno + 1
            if span >= LONG_FUNCTION_LINES:
                out.append({"kind": "long_function", "path": str(path), "line": node.lineno,
                            "name": node.name, "lines": span})
    return out


def _string_literals(tree: ast.AST) -> Iterable[Tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield getattr(node, "lineno", 0), node.value


def analyze(root: Path, paths: Sequence[str]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    files = _iter_python_files(root, paths)
    markers: List[Dict[str, Any]] = []
    parsed = 0
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            findings.append({"kind": "syntax_error", "path": str(path),
                             "line": exc.lineno or 0, "message": str(exc)})
            continue
        parsed += 1
        findings.extend(_unused_imports(path, tree))
        findings.extend(_duplicate_functions(path, tree))
        findings.extend(_long_functions(path, tree))
        for lineno, literal in _string_literals(tree):
            if any(p.search(literal) for p in STALE_PATTERNS):
                findings.append({"kind": "stale_path", "path": str(path),
                                 "line": lineno, "literal": literal[:160]})
        for lineno, line in enumerate(text.splitlines(), 1):
            if MARKER_RE.search(line):
                markers.append({"path": str(path), "line": lineno, "text": line.strip()[:160]})
    return {
        "root": str(root),
        "files_scanned": len(files),
        "files_parsed": parsed,
        "findings": findings,
        "markers": markers,
    }


def build_plan(report: Dict[str, Any]) -> Dict[str, Any]:
    auto: List[Dict[str, Any]] = []
    manual: List[Dict[str, Any]] = []
    for finding in report["findings"]:
        if finding["kind"] == "unused_import" and finding.get("single_line"):
            auto.append({"action": "remove_unused_import", **finding})
        else:
            manual.append(finding)
    return {"auto_fixable": auto, "manual_review": manual,
            "markers": report["markers"]}


def _rewrite_import_line(line: str, unused_names: set) -> Optional[str]:
    """Return the rewritten line, or None to delete it, or the original if unsafe."""
    stripped = line.strip()
    if "#" in stripped:
        return line  # inline comment: leave for a human
    if stripped.startswith("from ") and " import " in stripped:
        head, tail = stripped.split(" import ", 1)
        if "(" in tail or ")" in tail:
            return line
        parts = [p.strip() for p in tail.split(",") if p.strip()]
        kept = [p for p in parts if (p.split(" as ")[-1].strip() if " as " in p else p) not in unused_names]
        if not kept:
            return None
        if len(kept) == len(parts):
            return line
        indent = line[: len(line) - len(line.lstrip())]
        return indent + head + " import " + ", ".join(kept) + "\n"
    if stripped.startswith("import "):
        if "," in stripped:
            return line
        return None
    return line


def apply_plan(root: Path, plan: Dict[str, Any]) -> Dict[str, Any]:
    by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in plan["auto_fixable"]:
        by_file[item["path"]].append(item)
    changed_files: List[str] = []
    changes = 0
    for path_str, items in by_file.items():
        path = Path(path_str)
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        file_changed = False
        # Apply from bottom to top so earlier line numbers stay valid.
        for item in sorted(items, key=lambda x: x["line"], reverse=True):
            idx = item["line"] - 1
            if idx < 0 or idx >= len(lines):
                continue
            unused = {n["name"] for n in item["names"]}
            new_line = _rewrite_import_line(lines[idx], unused)
            if new_line == lines[idx]:
                continue
            if new_line is None:
                del lines[idx]
            else:
                lines[idx] = new_line
            changes += 1
            file_changed = True
        if file_changed:
            path.write_text("".join(lines), encoding="utf-8")
            changed_files.append(path_str)
    return {"changes": changes, "files": changed_files}


def _print_report(report: Dict[str, Any], plan: Dict[str, Any], applied: Optional[Dict[str, Any]] = None) -> None:
    print("cleanup audit: %d file(s) scanned, %d parsed" % (report["files_scanned"], report["files_parsed"]))
    kinds: Dict[str, int] = defaultdict(int)
    for f in report["findings"]:
        kinds[f["kind"]] += 1
    print("findings: " + (", ".join("%s=%d" % (k, kinds[k]) for k in sorted(kinds)) or "none"))
    print("auto-fixable: %d  manual review: %d  markers: %d"
          % (len(plan["auto_fixable"]), len(plan["manual_review"]), len(plan["markers"])))
    for item in plan["auto_fixable"][:40]:
        names = ", ".join(n["name"] for n in item["names"])
        print("  FIX  %s:%d unused import (%s)" % (item["path"], item["line"], names))
    for item in plan["manual_review"][:40]:
        detail = item.get("name") or item.get("literal") or item.get("message") or ""
        print("  TODO %s:%d %s %s" % (item["path"], item.get("line", 0), item["kind"], detail))
    if applied is not None:
        print("applied: %d change(s) in %d file(s)" % (applied["changes"], len(applied["files"])))
        for path in applied["files"]:
            print("  edited " + path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI-assisted static cleanup audit (analyse -> plan -> fix)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--paths", nargs="*", default=[], help="files/dirs relative to --root")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fix", action="store_true", help="apply the auto-fixable plan, then re-analyse")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    before = analyze(root, args.paths)
    plan = build_plan(before)
    applied = None
    if args.fix and plan["auto_fixable"]:
        applied = apply_plan(root, plan)
        after = analyze(root, args.paths)
        plan_after = build_plan(after)
        if args.json:
            print(json.dumps({"before": before, "plan": plan, "applied": applied,
                              "after": after, "plan_after": plan_after}, indent=2))
            return 0
        _print_report(before, plan, applied)
        print("--- after fix ---")
        _print_report(after, plan_after)
        return 0
    if args.json:
        print(json.dumps({"report": before, "plan": plan}, indent=2))
    else:
        _print_report(before, plan, applied)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
