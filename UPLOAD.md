# Upload this folder to GitHub

This directory (`github_package/`) is a **clean release tree**. Upload **only this folder’s contents** as the repository root (not the full local project, which still contains weights, figure scripts, and manuscript drafts).

## Suggested repository names

| Preference | Suggested name | Why |
|------------|----------------|-----|
| **Recommended** | `accounting-aware-marl-hybrid-dr` | Matches the paper title; clear and searchable |
| Short | `marl-hybrid-dr-evaluation` | Emphasises evaluation protocol |
| Venue-flavoured | `iet-smart-grid-marl-hybrid-dr` | Ties to IET Smart Grid (optional; rename later if rejected) |
| Protocol-first | `dr-marl-admissibility` | Highlights ρ^w / LP admissibility contribution |

GitHub URL example:

```text
https://github.com/<your-username>/accounting-aware-marl-hybrid-dr
```

## Create the repository (CLI)

From **inside** this folder:

```bash
cd github_package
git init
git add .
git status
git commit -m "Initial public release: simulator, Path-2 evaluation scripts, and frozen JSON results."
```

Then create an empty GitHub repo (no README) and push:

```bash
git branch -M main
git remote add origin https://github.com/<your-username>/accounting-aware-marl-hybrid-dr.git
git push -u origin main
```

Or use GitHub’s web UI: **New repository** → upload / drag the contents of this folder.

## Before you push — checklist

- [ ] Replace `[Authors]` / citation placeholders in `README.md`
- [ ] Set the corresponding-author email in `ARTIFACTS.md` / paper
- [ ] Confirm `git status` shows **no** `.pt` files and **no** `generate_*.py` scripts
- [ ] Optional: add a GitHub Topics set such as `reinforcement-learning`, `demand-response`, `multi-agent`, `smart-grid`

## Intentionally excluded from this release

- `results/path2/checkpoints/*.pt` (weights) → request via `ARTIFACTS.md`
- `scripts/generate_*.py` and any `figures/` folder → request via `ARTIFACTS.md`
- Quick / intermediate JSON dumps (only final Path-2 tables are shipped)
- Full `manuscript/` Overleaf / IEEE revision trees
- Local virtualenvs and IDE folders
