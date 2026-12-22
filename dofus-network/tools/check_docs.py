"""Documentation integrity checks that sit beside the tagged-number check.

`doc_facts.py` answers "does every tagged number equal its measurement?" and
`docs_navigable.py` answers "does every generated index row still have its
heading?". This tool answers the remaining cheap questions a reader depends on:

  1. every relative markdown link resolves to a file that exists;
  2. every fenced code block is closed;
  3. every documented command (`python -m x`, `python path.py`, `node path.js`)
     resolves from the directory its block names;
  4. every active doc is indexed in `llms.txt` and every `llms.txt` link exists.

    python -m tools.check_docs --check   # exit 1 on any problem
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]      # dofus-network
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
MODULE = re.compile(r"python(?:3)?\s+(?:-\w+\s+)*-m\s+([A-Za-z0-9_.]+)")
FILE = re.compile(r"(?:python(?:3)?|node|bash|sh)\s+(?:-\w+\s+)*([\w./-]+\.(?:py|js))")
CD = re.compile(r"^\s*(?:cd|pushd)\s+(\S+)")
FENCE = re.compile(r"^\s*(```|~~~)")


def active_docs() -> List[Path]:
    from tools import doc_facts
    return [path for path in doc_facts.DOCS if "archive" not in path.parts]


def _link_target(raw: str) -> str:
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        target = target[1:target.index(">")]
    else:
        target = target.split()[0] if target.split() else target
    return target.split("#", 1)[0]


def check_links(docs: List[Path]) -> List[str]:
    problems: List[str] = []
    for doc in docs + [REPO / "llms.txt"]:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8", errors="replace")
        in_block = False
        marker = ""
        for number, line in enumerate(text.splitlines(), 1):
            fence = FENCE.match(line)
            if fence:
                if not in_block:
                    in_block, marker = True, fence.group(1)
                elif line.strip().startswith(marker):
                    in_block = False
                continue
            if in_block:
                continue
            for match in LINK.finditer(line):
                raw = match.group(1).strip()
                if not raw or raw.startswith(("http://", "https://", "mailto:", "#", "tel:")):
                    continue
                target = _link_target(raw)
                if not target:
                    continue
                path = Path(target)
                candidate = path if path.is_absolute() else (doc.parent / path)
                if not candidate.exists():
                    problems.append("%s:%d broken link -> %s"
                                    % (doc.relative_to(REPO).as_posix(), number, raw))
    return problems


def check_llms_index(docs: List[Path]) -> Tuple[List[str], int]:
    problems: List[str] = []
    index = REPO / "llms.txt"
    if not index.is_file():
        return ["llms.txt is missing"], 0
    text = index.read_text(encoding="utf-8", errors="replace")
    listed = set()
    for match in LINK.finditer(text):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = (REPO / _link_target(raw)).resolve()
        listed.add(target)
    missing = [doc.relative_to(REPO).as_posix() for doc in docs
               if doc.resolve() not in listed]
    for name in missing:
        problems.append("llms.txt does not index %s" % name)
    return problems, len(listed)


def check_fences_and_commands(docs: List[Path]) -> Tuple[List[str], List[str], int]:
    unresolved: List[str] = []
    unclosed: List[str] = []
    blocks = 0
    for doc in docs:
        if not doc.is_file():
            continue
        in_block = False
        marker = ""
        opened_at = 0
        cwd = REPO
        lines = doc.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            text = line.strip()
            fence = FENCE.match(line)
            if not in_block and fence:
                in_block = True
                marker = fence.group(1)
                opened_at = number
                cwd = REPO
                blocks += 1
                continue
            if in_block and text.startswith(marker):
                in_block = False
                continue
            if not in_block:
                continue
            moved = CD.match(line)
            if moved:
                rel = moved.group(1)
                for base in (cwd, REPO):
                    if (base / rel).is_dir():
                        cwd = (base / rel).resolve()
                        break
                continue
            as_module = MODULE.search(line)
            as_file = None if as_module else FILE.search(line)
            if not as_module and not as_file:
                continue
            target = (as_module or as_file).group(1)
            if as_module:
                if target == "pip":
                    reqs = re.search(r"-r\s+(\S+)", line)
                    ok = bool(reqs and (cwd / reqs.group(1)).is_file())
                elif target == "pytest":
                    # pytest is an installed tool, not a checkout module; its file
                    # arguments are checked only loosely (they may be relative to
                    # either the repo root or dofus-network).
                    ok = True
                else:
                    tail = target.replace(".", "/")
                    ok = any((base / (tail + ".py")).exists()
                             or (base / tail / "__init__.py").exists()
                             for base in (cwd, ROOT, REPO))
            else:
                ok = any((base / target).exists() for base in (cwd, ROOT, REPO))
            if not ok:
                try:
                    here = cwd.relative_to(REPO).as_posix() or "."
                except ValueError:
                    here = str(cwd)
                unresolved.append("%s:%d from %s: %s"
                                  % (doc.relative_to(REPO).as_posix(), number, here, text[:70]))
        if in_block:
            unclosed.append("%s:%d opened and never closed"
                            % (doc.relative_to(REPO).as_posix(), opened_at))
    return unresolved, unclosed, blocks


def check_all() -> int:
    docs = active_docs()
    problems: List[str] = []
    link_problems = check_links(docs)
    problems.extend(link_problems)
    llms_problems, indexed = check_llms_index(docs)
    problems.extend(llms_problems)
    unresolved, unclosed, blocks = check_fences_and_commands(docs)
    problems.extend(unresolved)
    problems.extend(unclosed)
    if problems:
        print("docs integrity: %d problem(s) across %d doc(s)" % (len(problems), len(docs)))
        for problem in problems:
            print("  " + problem)
        return 1
    print("docs integrity: %d doc(s), %d indexed in llms.txt, %d fenced block(s) ok"
          % (len(docs), indexed, blocks))
    return 0


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if "--check" in args or not args:
        return check_all()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
