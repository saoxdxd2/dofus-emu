# Goal (verbatim request)
Apply OOP rules to this project (it looks chaotic / non-OOP) and remove trash code without mercy.

Start SHA: 9b67aab398a61d836dcdf138bb27b0851c27c61b
Dirty worktree: yes (only .agents/scratchpad.md pre-existing) — do not revert.

## Assumptions (to confirm/refine after scouts)
- Mixed-language monorepo: C# desktop (dotnet 10), Python tools/auth, Node server. No .sln; 3 csproj in desktop/.
- C# desktop has huge god classes (FarmEngine.cs ~217KB, MainForm.cs ~160KB) — prime SRP split candidates.
- Existing agent branches in .worktrees/ are for a DIFFERENT goal (boss mechanics/training); NOT to be reused for this refactor.
- Trash = backups/temps/duplicates/dead scripts; must not delete live game logic without build/test evidence.

## Success criteria (concrete, per language; refine after scout maps)
- C#: god classes split into single-responsibility classes; Linux/Windows duplicate clusters consolidated; dotnet build green; dotnet test green.
- Python: duplicate/trash scripts removed or consolidated; py_compile/pytest green.
- Node: server builds/runs; npm test green.
- Trash removal must be evidenced (file list + reason) and never break the build.

## Waves
Wave 0: scout map (in progress — C# desktop scout + Python/Node scout).
Wave 1+: defined after scout maps; one wave per language/area, disjoint write-sets.

## Decisions
(none yet)

## Open items
- absorb C# scout map (god classes, dups, trash, build/test commands)
- absorb Python/Node scout map (god scripts, dups, trash, build/test commands)
- define Wave 1+ with disjoint write-sets
- dispatch workers; integrate; verify full build+suite green on base