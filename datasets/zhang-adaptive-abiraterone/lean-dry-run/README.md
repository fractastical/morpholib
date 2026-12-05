# Lean dry run: record copies

Copies of files the builder wrote under `claim-sources/cancer-cell-cooperation/models/zhang-adaptive-abiraterone/scratch/`
in the Delphi worktree, where `scratch/` is git-ignored:

- `propose-dry-run.json`: output of `node lean/registry/propose.mjs <AdaptiveSuppression.lean> --meta <adaptive-suppression.meta.json>`,
  run without `--write`. Nothing was registered.
- `extra-mutants.json`: the relations of the theorem statement that `propose.mjs` does not flip, flipped by hand and compiled.
- `make_result.py`, `make_run_record.py`: the programs that assembled `result.json` and the run record from `run.json`.
  They resolve paths from their place in the Delphi worktree and are kept here as a record, not to be run from here.
