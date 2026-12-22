# Campaign records

Launch scripts and logs of the offset campaigns behind the chapter's aSyn results, kept as a record of the exact
flags used. They are not meant to be run as they are: they hard-code the absolute paths of the machine and git
worktree they ran in. To rerun the campaign, use `../../e2e.sh full`, which takes its flags from these files.

| File | What it is |
|---|---|
| `_campaign_offset_20261207.sh` | SigmaMSE seqclu3 campaign, median offset anchored on residues 19-21 and 71-76 (2026-12-07) |
| `_campaign_offset_resume_20261207.sh`, `.out` | Fallback that waited for the 2026-12-07 campaign and resumed it if needed; its log shows nothing was left to do |
| `_campaign_offset71_20261208.sh`, `.out` | The same campaign with the offset anchored on residues 71-76 only (2026-12-08); the chapter's `*-offset71` results |
| `_plot_offset_20261207.sh` | Per-ensemble free-energy plot flags (`analysis/plot_feature_distributions_aSyn_conditions.py`) |
