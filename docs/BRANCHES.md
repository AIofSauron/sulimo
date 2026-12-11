# Branches: how work reaches main

## Post-Finals Branches (from `final-2026-12-10`)

Tag **`final-2026-12-10`** (`424d2844`) freezes the exact codebase that flew at the AIGP Finals (`23.92 s`, 5th place). Post-competition work splits across two parallel branches:

| Branch | Base | Purpose |
| :--- | :--- | :--- |
| `main` (`final-2026-12-10`) | `424d2844` | Immutable competition record of what flew on Dec 10, 2026. |
| `cleanup/open-source` | `final-2026-12-10` | Clean, privacy-scrubbed, well-documented public release preparation (see `BRANCH.md` and `OPEN_SOURCE_CLEANUP_PLAN.md`). No novel flight-stack features. |
| `dev/future` | `final-2026-12-10` | Future R&D and private-fork staging: competition debrief, NMPC/MPCC & VIO roadmap, physics-based propulsion/battery modeling, and hardware upgrades (inherits clean docs from `cleanup/open-source`). |

---

## Pre-Finals Convention (historical)

**Push to `main` only** (Neel, 2026-12-06). Work is pushed to `main` and nowhere else: no feature, integration or mirror branch is
pushed (the `new_slam` mirror of `main` stopped on 2026-12-06). This replaces the integration-branch convention of 2026-10-18, which
had not been followed since 2026-11-12 (from then on work landed on `main` directly).

## The rule

1. **Only `main` is pushed**, and only when the owner says so (Neel, 2026-11-10).
2. **Fast-forward only, never a force push.** Before pushing, fetch, rebase your local commits onto `origin/main` and run the checks
   again; the push is then a fast-forward (`git push origin HEAD:main`). A rejected push means `main` moved: fetch and rebase again,
   never `--force` or `--force-with-lease`.
3. **Local branches and worktrees are fine** for work in progress. New worktrees go under `wt/<name>` beside the main checkout; a
   local branch tracks `origin/main`, never someone else's branch (a bare `git pull` on a branch tracking another person's branch
   merges their work in).
4. **Another person's work is theirs.** Never delete, rename, rebase or push to their branches or tags.
5. **Old work is archived with a tag**, not kept as a branch: an annotated tag `archive/<name>` at its tip, pushed, then the remote
   branch deleted. `git branch <name> archive/<name>` restores it.
6. **`git worktree remove` deletes the worktree's ignored files without a word** (a clean `git status` does not show them). First
   list them with `git -C <worktree> status --ignored --porcelain` (the `!!` lines) and copy out anything that cannot be regenerated.
   Build products (`*.so`, `.build-hash`, `__pycache__`) can go; rendered videos, result tables, READMEs written beside them
   (`videos/` is ignored) and training outputs cannot. On 2026-10-18 a milestone video folder's tables and README were deleted this
   way. Remove a worktree with `git worktree remove` (never `--force`).

## Commands

```
# bring local work onto main and push it (a fast-forward; on the owner's word only)
git fetch origin main
git rebase origin/main
git push origin HEAD:main

# archive an old branch of yours
git tag -a archive/<name> origin/<name> -m "Archive of <name> before deletion"
git push origin refs/tags/archive/<name>
git push origin :refs/heads/<name>
git branch -D <name>

# before removing a worktree: its ignored files, which the removal deletes
git -C <worktree> status --ignored --porcelain | grep '^!!'
git worktree remove <worktree>

# the archived branches
git ls-remote --tags origin 'archive/*'
```
