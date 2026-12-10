# 2026 frozen-model A5 generalisation evaluation

- Evaluation date (local): 2026-12-10
- Reproducible command: `python -m scripts.evaluate_a5_2026`
- Fetch command used: `python -m src.data.fetch 2026`
- Frozen model artifacts: `models/pit_lap_regressor.joblib` and `models/pit_lap_classifier.joblib`.
- Model SHA-256: regressor `f438679f3189cb07bf7ad3fcfaed653c28abf16ce1051856704cd83637526425`; classifier `5913c682d3cffd099f5678c132fb463e87ec0d26de072b2ab61fb7eb8a8969fa`.
- Preexisting 2023-2025 cleaned laps rows: 77373; SHA-256 `608bbfad908ae5123de801736a84df7fb95bbc550bf25fe8604b947c872b47f6`.
- 2026 clean laps saved separately: `data/processed/2026/laps_clean.parquet`, 26907 rows; feature rows eligible for evaluation: 26907.
- 2026 API Race sessions listed: 25; non-cancelled sessions: 23; successfully fetched/eligible races: 23; cancelled/incomplete/future sessions: 2.
- Eligible prediction rows: regressor 15706; classifier 26907.
- 2025 comparable re-evaluation (frozen models, training-only features): regressor MAE 6.4838; classifier AP 0.1913, F1 0.2797.
- Originally published 2025 evaluation: regressor MAE 6.4833; classifier AP 0.1913, F1 0.2797.
- Frozen 2025 report and historical processed-data hash check: **passed**.

## Result summary

- Regressor 2026 MAE: **5.8006** laps versus the training-only, un-clipped median-stint baseline **11.6530**; absolute improvement **5.8524** laps (50.22%). It **beats** this baseline.
- Regressor baseline fallback rows for unseen 2026 circuit/compound pairs: **2,228**; global training-only median stint length: **18.0** laps.
- Project's zero-clipped median-stint baseline MAE in 2026: **9.1101**.
- Classifier 2026 average precision: **0.1987** versus positive prevalence **0.0957**; trapezoidal PR-AUC is **0.1982**. It **beats** prevalence on average precision.
- At the unchanged threshold **0.639**, classifier precision **0.1982**, recall **0.5196**, F1 **0.2869**; ROC-AUC **0.6812**.
- 2026 classifier confusion matrix (actual rows `[no pit, pit]`; predicted columns `[no pit, pit]`): `[[18919, 5413], [1237, 1338]]`.
- Compatible input schema/order: **yes**. Unseen categorical values were encountered in 11 feature/model comparisons; the saved encoders' explicit `handle_unknown='ignore'` behavior was used without remapping.

## Historical comparison

| Metric | 2025 | 2026 | Change (2026 - 2025) |
|---|---:|---:|---:|
| Regressor MAE (laps) | 6.4838 | 5.8006 | -0.6832 |
| Un-clipped median-stint baseline MAE | 10.9868 | 11.6530 | +0.6662 |
| Regressor improvement vs baseline (%) | 40.99 | 50.22 | +9.24 pp |
| Classifier prevalence | 0.0837 | 0.0957 | +0.0120 |
| Average precision | 0.1913 | 0.1987 | +0.0073 |
| ROC-AUC | 0.7221 | 0.6812 | -0.0408 |
| Precision @ 0.639 | 0.1937 | 0.1982 | +0.0045 |
| Recall @ 0.639 | 0.5030 | 0.5196 | +0.0167 |
| F1 @ 0.639 | 0.2797 | 0.2869 | +0.0073 |

The 2025 column is a comparable frozen-model re-evaluation using training-only
pit-loss features. The published 2025 scores remain unchanged and are listed
above for reference. Raw MAE changes are affected by eligible-row counts and
target distributions, so compare baseline-relative performance as well as
absolute error.

## Circuit results

- Regressor strongest relative baseline improvement: `Las Vegas` (71.49%, n=370); weakest: `Catalunya` (10.49%, n=789).
- Classifier highest and lowest 2026 AP among circuits meeting minimum sample criteria: Las Vegas (AP 0.445, n=989, positives=67); Monza (AP 0.086, n=1055, positives=69).
- Circuit classifier rows are flagged when fewer than 10 positives or fewer than 100 total samples. These are descriptive, not statistically independent observations.

## Feature compatibility and limitations

The frozen model's 24 input columns and order were compared against the 2026
features and fitted `ColumnTransformer`. Numeric columns are handled by the
saved median imputer; categorical columns use the saved most-frequent imputer
and one-hot vocabularies. Any unseen circuit/team/compound values are handled
only by the encoder's fitted `handle_unknown='ignore'` behavior and detailed in
`feature_compatibility.csv`. Numeric feature missing rates and 1st/99th
percentiles across train, 2025, and 2026 are also provided there. **Schema
compatibility does not mean distributional compatibility**, especially under
the 2026 regulation changes.

2026 feature rows were computed from observed current/prior-lap data and
pit-loss estimates calculated only from 2023-2024. The saved shared pit-loss
table and 2026 pit-loss estimates are not supplied to the model. Future pit events are used
only to create target labels. The evaluator selects only completed race rounds
with non-empty laps, stints, drivers, and pit endpoints so an empty/missing pit
endpoint is not silently treated as a no-stop label. Optional endpoint
availability is listed in `data_availability.csv`.

The regression target exists only when a later pit is observed; this excludes
censored no-more-pit rows. Classifier labels on a race without complete timing
could be censored, which is why incomplete race rounds are excluded. Results
are lap-level metrics; adjacent laps are correlated, and no lap-level
independence claim or confidence interval is made.

## Leakage and frozen-asset integrity audit

- No model fit or save call is made; predictions load the existing joblib artifacts.
- Training and baseline medians use only 2023-2024 historical rows. Feature-building pit-loss estimates are independently recomputed from those same seasons.
- The frozen classifier threshold is 0.639, selected by maximum F1 on race-grouped 2023-2024 training out-of-fold predictions; no 2025 or 2026 holdout labels tune it.
- The A5 target columns are absent from the model feature list. Future pit data is used only for labels.
- Race progress is computed using the race's observed maximum lap, but is not an A5 input column.
- 2026 pit-loss estimates do not enter 2026 model features; pit-loss estimates are recomputed from 2023-2024 only.
- The persisted shared `data/processed/pit_loss.parquet` does **not** match a 2023-2024-only estimate (24 saved circuit rows vs 23 training-only rows). The current pipeline computes training-season pit loss before feature building, so this evaluator follows that temporal-safe path. The earlier saved 2025 feature cache has 2594 `undercut_threat` values that differ from this training-only reconstruction; A5 model artifacts do not contain a data/feature fingerprint to prove which pit-loss version was used when fitting.
- Persisted pit-loss matches the 2023-2024-only estimate: **no**.
- Model, historical processed data, historical evaluation reports, and pre-existing raw caches were hashed before/after this evaluator; see `integrity_hashes.csv`. Overall frozen-file check: **passed**.

## Data issues

- 2 race sessions were not eligible for prediction; inspect `data_availability_summary.md` for exact rounds, endpoint counts, and exclusions.
- Calendar identity anomaly flags: 2 sessions share a meeting name with different circuits: Bahrain Grand Prix (session 11261, circuit Sakhir, location Sakhir, country Bahrain, cancelled); Bahrain Grand Prix (session 11731, circuit Kuala Lumpur, location Kuala Lumpur, country Bahrain, not cancelled). They remain separately listed and in the headline results when the API marked them active; interpret affected circuit results cautiously.
- OpenF1 marks the Sakhir Bahrain and Jeddah Saudi Arabian Race sessions cancelled; the active Bahrain-named session is in Kuala Lumpur while its country field says Bahrain. Its 1,145 laps remain in the headline evaluation because the API marks it active, but this unresolved calendar/data-provenance anomaly makes the season-level result provisional.
- The OpenF1 `starting_grid` endpoint returned zero records across all 23 fetched races. The fetcher did obtain 501 qualifying `session_result` records; missing grid positions are left missing and handled only by the saved model imputer.
- Distinct 2026 compound values: HARD, INTERMEDIATE, MEDIUM, SOFT, UNKNOWN.
- Missing/non-numeric raw lap durations: 100; cleaned lap-time rows missing: 92.
- Missing tyre ages: 85; missing compounds: 85.
- No missing race/driver identifiers, duplicate driver-lap keys, or unmapped numeric driver identifiers were permitted into the processed dataset.

## Generated files

- `regressor_metrics.csv`, `classifier_metrics.csv`
- `regressor_by_circuit.csv`, `classifier_by_circuit.csv`
- `regressor_predictions.csv`, `classifier_predictions.csv`
- `regressor_predictions_2025_comparable.csv`, `classifier_predictions_2025_comparable.csv`
- `feature_compatibility.csv`, `feature_compatibility.md`
- `pit_loss_provenance.csv`
- `data_availability.csv`, `data_availability_summary.md`
- `data_quality.csv`, `integrity_hashes.csv`
- `classifier_precision_recall_2025_2026.png`
- `classifier_confusion_matrix_2025.png`, `classifier_confusion_matrix_2026.png`
