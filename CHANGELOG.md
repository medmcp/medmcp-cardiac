# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-09

### Changed

- Every tool follows MedMCP's file convention (`_outputs.py`, convention version 1, copied unchanged from medmcp-template). What the tools compute and write is unchanged; only names and places are. Images derived from an image stay beside it, named `<stem>[_phase-X]_desc-<method>[_dseg]`; tables move to `<workspace>/results/medmcp/cardiac/` under the source's folders; every file gets a `.json` sidecar (sources, tool, version, settings); label maps get an `index`/`name` table `<name>_dseg.tsv` instead of the `label,structure` CSV. An `output_dir` the user names still takes every output, with the new names. Each tool returns the sidecar paths (`sidecar_paths`, or `sidecar_path` for `regional_wall_analysis`), and the segmentation tools also `ed_labels_path` / `es_labels_path`.
- `cardiac_calcium_score` reads a mask's label names from `<mask>_dseg.tsv` (`index`, `name`), as the TotalSegmentator stack now writes it (`ct_desc-totalseg_dseg.tsv`), and falls back to the older `<stem>_labels.csv` (`label`, `structure`).

| Tool | Before (beside the input, or `output_dir`) | After |
|---|---|---|
| `segment_cine_sax`, `segment_cine_lax4c` | `cine_dseg.nii.gz`, `cine_labels.csv` | beside the input: `cine_desc-cinema_dseg.nii.gz`, `cine_desc-cinema_dseg.tsv` (+ `.json`) |
| | `cine_ed.nii.gz`, `cine_ed_dseg.nii.gz`, `cine_ed_labels.csv` (`_es` likewise) | beside the input: `cine_phase-ED_desc-cinema.nii.gz`, `cine_phase-ED_desc-cinema_dseg.nii.gz`, `cine_phase-ED_desc-cinema_dseg.tsv` (`phase-ES` likewise) |
| `segment_cine_sax`, `cardiac_function` | `cine_volumes.csv`, `cine_function.csv` | `results/medmcp/cardiac/<case folders>/cine_volume-curves.csv`, `cine_ventricular-function.csv` |
| `segment_cine_lax4c` | `4ch_areas.csv` | `results/medmcp/cardiac/<case folders>/4ch_area-curves.csv` |
| `regional_wall_analysis` | `cine_segments.csv` | `results/medmcp/cardiac/<case folders>/cine_aha-segments.csv` |
| `cardiac_calcium_score` | `ct_calcium_dseg.nii.gz`, `ct_calcium_labels.csv` | beside the CT: `ct_desc-agatston_dseg.nii.gz`, `ct_desc-agatston_dseg.tsv` |
| | `ct_calcium_lesions.csv` | `results/medmcp/cardiac/<case folders>/ct_calcium-lesions.csv` |

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.


## [0.1.0] - 2026-11-30

First cut of `medmcp-cardiac` — the cine cardiac MRI stack for MedMCP. **Not licensed
for clinical use.** CineMA is not a medical device.

### Added

- Releases: a `vX.Y.Z` tag is checked against `pyproject.toml` and CHANGELOG, then publishes signed `:X.Y.Z`, `:X.Y` and `:latest` images with a GitHub Release; the image and the MCP handshake report the stack's version.
- `cardiac_function` warns when the RV result is implausible (RVEF outside 10–85 %, or a larger RV at end-systole) and when the myocardial volume changes by more than 15 % between ED and ES. Before, such results came back without a warning.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- `segment_cine_sax` — CineMA short-axis cine segmentation (RV, myocardium, LV) on every frame; writes a 4D `*_dseg.nii.gz`, a label CSV, and ED/ES image + label pairs the workspace viewer can overlay.
- `cardiac_function` — EDV, ESV, SV, EF for both ventricles and LV mass from a cine label map, optionally indexed to body surface area; per-frame volume CSV.
- Three checkpoints (`mnms2` default, `mnms`, `acdc`), all baked into the image; the build reads the list from `tools/checkpoints.py`.
- CineMA model code vendored from a pinned commit (`scripts/vendor-cinema.sh`) instead of the upstream package, whose exact pins (numpy 1.26) and training-only deps (wandb, plotly, MONAI, SimpleITK) do not fit the image or Python 3.13.
- Shared device convention (`auto` → cuda > mps > cpu, resolved device reported, CPU runs warn) and deterministic input checks (frame/slice counts, spacings, CT-like intensities) that warn, never block.
- Inference in a subprocess so stdout stays clean for MCP framing and the server imports no torch; the tool, `server_config` and the image label share one timeout, enforced by a test.
- Container image: `FROM medmcp-base`, torch 2.7.1 cu128, `org.medmcp.stack` label, `HF_HUB_OFFLINE=1` at run time; arm64 lock walk test.
- `segment_cine_lax4c` — the four-chamber long-axis view with CineMA's 2D model: per-plane label maps, LV/RV areas and fractional area change.
- `regional_wall_analysis` — AHA 16-segment wall thickness at ED/ES and systolic thickening from the short-axis segmentation, oriented on the RV insertion points; per-segment CSV (the data of a bullseye).
- `cardiac_calcium_score` — Agatston score, volume and lesion list on non-contrast CT inside a heart mask from the TotalSegmentator stack; cardiac, not coronary.
- Cardiac output and index from `heart_rate_bpm` in `cardiac_function` and `segment_cine_sax`.
- `cardiac-function` skill.
