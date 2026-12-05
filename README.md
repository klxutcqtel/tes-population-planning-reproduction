# Direct Transfer and Fixed-Layout Current Adjustment in Population Planning for Transcranial Electrical Stimulation

Analysis and figure scripts for the study of four- and six-electrode population plans on 38 MRI-derived head models, held-out loss recovery, 0.01 mA current adjustment, and off-target-weight sensitivity.

## Software and inputs

The numerical analysis used Python 3.13.9, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3, and Matplotlib 3.10.0. The sensitivity search also uses CVXPY with Clarabel. Cortical maps use the SimNIBS 4.6 Python environment with h5py and numba.

Restore these inputs from the study archive at the indicated paths before running the scripts. The local numerical archives are named `transfer_study_v1_release_2026-10-29.zip` and `mri_adaptation_v1_release_2026-10-29.zip`.

- Population analysis — `transfer_study_v1/data/frozen/` and `transfer_study_v1/audit/{frozen_analysis,packaged_inputs}.json`. Restore `transfer_study_v1/results/individual_full_oracles.json` to reuse archived individual full-layout solutions.
- Finite-step adaptation — `transfer_study_v1/mri_adaptation_v1/PROTOCOL.md` and, if available, the archived `data/` and `audit/input_manifest.json` within that directory. The adaptation runner can regenerate the input copies and manifest from the population outputs.
- Physical field metrics and sensitivity — `transfer_study_v1/data/protocol_v2.json`, `external_replication_v1/protocol.json`, `external_replication_v1/qa_exclude_fz_v2/coefficient_manifest.json`, and the field QA files named by that manifest. Restore `transfer_study_v1/lambda_sensitivity_v1/results/groups/` to replay archived group checkpoints.
- Cortical maps — the lead-field transfer audit and anatomy QA file under `external_replication_v1/` and the HDF5 lead field at the path recorded in the audit. See `load_archive()` in `transfer_study_v1/review_addendum/plot_representative_cortical_fields.py`.

The public [Boayue et al. head models on OSF](https://doi.org/10.17605/OSF.IO/EXBD5) are the upstream anatomical resource. The study-specific coefficients, audit files, and checkpoints are part of the separate study archive.

The population verifier checks every file listed in `audit/packaged_inputs.json`, including archived provenance documents under `audit/source_documents/`. Restore those documents from the population archive before verification.

## Reproduce

Run from the repository root after restoring the inputs:

```sh
mkdir -p transfer_study_v1/{audit,results,figures,manuscript}
mkdir -p transfer_study_v1/mri_adaptation_v1/{audit,results,figures}

python transfer_study_v1/code/analyze.py
python transfer_study_v1/code/verify.py
python transfer_study_v1/code/supplement.py
python transfer_study_v1/mri_adaptation_v1/code/run.py
python transfer_study_v1/mri_adaptation_v1/code/verify.py
python transfer_study_v1/review_addendum/reconstruct_field_metrics.py
python transfer_study_v1/lambda_sensitivity_v1/run.py --workers 6
python transfer_study_v1/lambda_sensitivity_v1/plot_summary.py
```

The population analysis uses archived group search outputs. Add `--recompute-oracles` to rerun the individual full-layout search. The sensitivity runner computes missing group checkpoints.

Use `transfer_study_v1/code/figures.py` and `transfer_study_v1/review_addendum/plot_recovery_stages.py` for numerical plots. Run `transfer_study_v1/lambda_sensitivity_v1/plot_cortical_changes.py` in the SimNIBS environment for the cortical panel. The individual entry point is `transfer_study_v1/mri_adaptation_v1/code/plan_one.py`; the adaptation verifier produces its example input.

Shared-current recovery is retrospective and uses the held-out anatomy. The individual prescriptions are computed offline.
