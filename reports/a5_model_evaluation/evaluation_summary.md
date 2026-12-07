# A5 model evaluation

- Evaluation date: 2026-12-07
- Models: `pit_lap_regressor.joblib` and `pit_lap_classifier.joblib` (loaded read-only with `joblib`; no fitting or saving).
- Training seasons: 2023, 2024; independent holdout: 2025.
- Clean lap dataset: `data\processed\laps_clean.parquet`; rows: 77373; SHA-256: `608bbfad908ae5123de801736a84df7fb95bbc550bf25fe8604b947c872b47f6`.
- Pit-loss dataset: `data\processed\pit_loss.parquet`; SHA-256: `103f52c6d26f288866871a9f573a283fdb31a013217d6aa8948d48f4f7aed880`.
- Feature source: `12e1faaee8aee9ca84de2527436330d0ed31b72d570b8357acf63083e8d921b4`; rows: 77373; columns: 38.
- Season split rows: training `51108`; holdout `26265`.
- Holdout feature-frame digest: `31a009c90f8336a48d902d9480cb730b8eaeff8af413839a6aa8efab7ce48e1c`.
- Model SHA-256: regressor `f438679f3189cb07bf7ad3fcfaed653c28abf16ce1051856704cd83637526425`; classifier `5913c682d3cffd099f5678c132fb463e87ec0d26de072b2ab61fb7eb8a8969fa`.
- Read-only source/model integrity check after evaluation: **passed**.
- 2025 holdout frame hash before/after predictions: `31a009c90f8336a48d902d9480cb730b8eaeff8af413839a6aa8efab7ce48e1c` / `31a009c90f8336a48d902d9480cb730b8eaeff8af413839a6aa8efab7ce48e1c` (**unchanged**).

## Training implementation verified from source and saved artifacts

- Regression target: `laps_to_next_pit`, the number of laps until the next future in-lap; rows without a known future in-lap have a missing regression target and are excluded from regression training/evaluation.
- Classification target: `pits_within_3`, true when the next in-lap is no more than three laps away.
- Exact A5 input columns (24): `lap_number, lap_time_s, fuel_corrected_time_s, position, grid_position, is_sc, is_wet, air_temp, track_temp, rainfall, tyre_age, stint_number, compounds_used, two_compound_rule_satisfied, rolling_3_lap_pace, degradation_slope, cumulative_race_time, gap_ahead, gap_behind, gap_leader, undercut_threat, circuit, team, compound`. Regression/classification targets and `pits_next_lap` are not model inputs.
- Preprocessing: numeric median imputation; categorical most-frequent imputation followed by one-hot encoding (`handle_unknown="ignore"`).
- Saved regressor: XGBRegressor; parameters `{"eval_metric": "mae", "learning_rate": 0.05, "max_depth": 3, "n_estimators": 150, "objective": "reg:squarederror", "random_state": 42, "scale_pos_weight": null}`.
- Saved classifier: XGBClassifier; parameters `{"eval_metric": "aucpr", "learning_rate": 0.05, "max_depth": 2, "n_estimators": 150, "objective": "binary:logistic", "random_state": 42, "scale_pos_weight": 11.428988326848248}`.
- Training/validation within 2023–2024: five-fold `GroupKFold` by race. Regression parameters selected by mean fold MAE; classifier parameters selected by mean fold average precision. The classifier threshold is selected by maximum F1 on training out-of-fold predictions.

## Reproducible command and methodology

Run from the repository root with `python -m scripts.evaluate_a5`. The script
uses the persisted race-state Parquet only when its input-data and feature-code
manifest matches; otherwise it rebuilds features using the existing
`build_features` implementation without changing the saved artifact or models.
The evaluation uses `split_by_season`: 2023–2024 training rows and 2025 holdout
rows. It evaluates exactly rows with non-null targets, as the original A5
training/evaluation code did. The fitted preprocessing pipelines impute missing
predictors; this evaluation does not drop rows for missing predictor values.

The regressor predicts `laps_to_next_pit`. The requested baseline uses
completed-stint medians grouped by circuit and compound, calculated only from
2023–2024, then subtracts current tyre age without clipping the result. Unseen
circuit/compound combinations fall back to the global median completed stint
length from those training seasons. The table also includes the project's
original A4 baseline, which uses the same training-only medians but clips
predicted remaining laps at zero.

The classifier predicts `pits_within_3`. The reported PR-AUC
matches project code's `average_precision_score`; trapezoidal area under the
precision-recall curve is reported separately. Threshold metrics use the
existing saved threshold `0.639`. The training code
documents selecting this threshold by maximum F1 on race-grouped out-of-fold
predictions from 2023–2024; no 2025 label was used to select it. The threshold
is present in `reports\a5_metrics.csv`, not embedded in either
model artifact.

## Reproduced saved metrics

- `A5 XGBoost regressor` MAE: saved `6.483000`, reproduced `6.483258`, difference `+0.000258`.
- `A5 XGBoost classifier` PR-AUC: saved `0.191000`, reproduced `0.191333`, difference `+0.000333`.
- `A5 XGBoost classifier` F1: saved `0.280000`, reproduced `0.279681`, difference `-0.000319`.
- `A5 XGBoost classifier` Selected threshold: saved `0.639000`, reproduced `0.639000`, difference `+0.000000`.
- A4 baseline MAE: saved `9.127000`, reproduced with the project's non-negative clamp `9.126905`.

The saved summary is in `reports/a5_metrics.csv`. The regressor's previously
reported MAE of 6.483 and classifier PR-AUC/F1 of 0.191/0.280 are confirmed
only if their reproduced values in the comparison above match within rounding.

## Regressor results

- Evaluated rows: **14964**
- ML MAE: **6.4833 laps**
- Requested median-stint baseline MAE: **10.9868 laps**
- Absolute MAE improvement (baseline − ML): **4.5035 laps**
- Relative MAE improvement: **40.99%**
- Project A4 non-negative baseline MAE: **9.1269 laps**
- Rows using global training-only baseline fallback: **1037**
- Global median completed training stint length used for fallback: **18.00 laps**

| circuit            | samples | ml_mae  | median_stint_baseline_mae | project_a4_baseline_mae | absolute_mae_improvement | percentage_mae_improvement | unseen_circuit_compound_rows |
| ------------------ | ------- | ------- | ------------------------- | ----------------------- | ------------------------ | -------------------------- | ---------------------------- |
| Suzuka             | 482     | 4.4804  | 12.3237                   | 9.3714                  | 7.8433                   | 63.6439                    | 0                            |
| Jeddah             | 387     | 4.1193  | 11.1550                   | 8.1370                  | 7.0357                   | 63.0722                    | 0                            |
| Las Vegas          | 370     | 3.5695  | 8.5622                    | 6.9527                  | 4.9926                   | 58.3103                    | 0                            |
| Melbourne          | 695     | 6.6801  | 14.2295                   | 11.3273                 | 7.5494                   | 53.0548                    | 468                          |
| Monte Carlo        | 855     | 14.0518 | 29.3942                   | 29.3942                 | 15.3423                  | 52.1951                    | 0                            |
| Mexico City        | 697     | 6.8042  | 14.2260                   | 10.2554                 | 7.4218                   | 52.1705                    | 0                            |
| Monza              | 606     | 9.5573  | 18.8358                   | 13.9662                 | 9.2785                   | 49.2598                    | 8                            |
| Spielberg          | 708     | 4.7026  | 9.1681                    | 7.3489                  | 4.4655                   | 48.7070                    | 50                           |
| Austin             | 556     | 5.7597  | 10.6430                   | 8.8103                  | 4.8833                   | 45.8827                    | 62                           |
| Singapore          | 582     | 6.8946  | 12.3239                   | 9.3127                  | 5.4293                   | 44.0551                    | 0                            |
| Silverstone        | 630     | 8.5273  | 14.9397                   | 10.7556                 | 6.4124                   | 42.9220                    | 0                            |
| Interlagos         | 767     | 5.4624  | 9.5476                    | 7.1695                  | 4.0851                   | 42.7872                    | 86                           |
| Baku               | 500     | 5.5355  | 9.5690                    | 7.0140                  | 4.0335                   | 42.1522                    | 0                            |
| Shanghai           | 387     | 4.5436  | 7.5013                    | 5.8579                  | 2.9577                   | 39.4297                    | 0                            |
| Miami              | 52      | 7.0105  | 11.0385                   | 4.8269                  | 4.0279                   | 36.4901                    | 0                            |
| Hungaroring        | 716     | 6.5756  | 10.1473                   | 8.1809                  | 3.5718                   | 35.1991                    | 0                            |
| Imola              | 689     | 5.3184  | 7.6401                    | 7.4543                  | 2.3217                   | 30.3883                    | 0                            |
| Yas Marina Circuit | 546     | 5.0767  | 7.0513                    | 6.0037                  | 1.9746                   | 28.0028                    | 0                            |
| Lusail             | 638     | 4.8517  | 6.6191                    | 5.9937                  | 1.7674                   | 26.7021                    | 0                            |
| Montreal           | 1252    | 8.8373  | 11.8890                   | 9.8906                  | 3.0517                   | 25.6683                    | 0                            |
| Zandvoort          | 972     | 6.3488  | 7.0072                    | 6.3354                  | 0.6584                   | 9.3964                     | 0                            |
| Catalunya          | 959     | 4.5947  | 5.0021                    | 4.6043                  | 0.4074                   | 8.1443                     | 0                            |
| Sakhir             | 604     | 3.7802  | 2.8924                    | 2.8245                  | -0.8878                  | -30.6950                   | 343                          |
| Spa-Francorchamps  | 314     | 5.0580  | 3.8535                    | 3.6338                  | -1.2045                  | -31.2578                   | 20                           |

## Classifier results

- Evaluated rows: **26265** (2199 positive; 24066 negative)
- Positive-class prevalence: **0.0837**
- Average precision (project PR-AUC): **0.1913**
- Trapezoidal PR-AUC: **0.1909**
- ROC-AUC: **0.7221**
- Precision / recall / F1 at threshold 0.639: **0.1937 / 0.5030 / 0.2797**
- Confusion matrix (rows = actual `[no pit, pit]`; columns = predicted `[no pit, pit]`): `[[19462, 4604], [1093, 1106]]`

![2025 holdout precision-recall curve](classifier_precision_recall.png)

![Confusion matrix at the saved threshold](classifier_confusion_matrix.png)

## Classifier by circuit

Circuit results are flagged as small-sample when there are fewer than
10 positives or fewer than
100 total examples. Such values are
descriptive only and should not be treated as reliable circuit rankings.

| circuit            | samples | positives | positive_prevalence | pr_auc_average_precision | f1_at_0_639 | precision_at_0_639 | recall_at_0_639 | small_sample_warning |
| ------------------ | ------- | --------- | ------------------- | ------------------------ | ----------- | ------------------ | --------------- | -------------------- |
| Jeddah             | 899     | 48        | 0.0534              | 0.4942                   | 0.5620      | 0.4658             | 0.7083          | False                |
| Sakhir             | 1129    | 126       | 0.1116              | 0.4742                   | 0.2706      | 0.5227             | 0.1825          | False                |
| Las Vegas          | 888     | 55        | 0.0619              | 0.3896                   | 0.2794      | 0.1692             | 0.8000          | False                |
| Yas Marina Circuit | 1156    | 81        | 0.0701              | 0.3823                   | 0.3684      | 0.3944             | 0.3457          | False                |
| Lusail             | 1070    | 121       | 0.1131              | 0.3567                   | 0.3593      | 0.2817             | 0.4959          | False                |
| Austin             | 1067    | 63        | 0.0590              | 0.3323                   | 0.3048      | 0.1833             | 0.9048          | False                |
| Suzuka             | 1059    | 63        | 0.0595              | 0.3215                   | 0.2409      | 0.1370             | 1.0000          | False                |
| Shanghai           | 1066    | 72        | 0.0675              | 0.3142                   | 0.3125      | 0.3571             | 0.2778          | False                |
| Catalunya          | 1204    | 162       | 0.1346              | 0.3104                   | 0.3487      | 0.2582             | 0.5370          | False                |
| Spielberg          | 1128    | 94        | 0.0833              | 0.2937                   | 0.3588      | 0.2480             | 0.6489          | False                |
| Imola              | 1207    | 107       | 0.0886              | 0.2765                   | 0.3320      | 0.2929             | 0.3832          | False                |
| Singapore          | 1229    | 69        | 0.0561              | 0.2713                   | 0.2527      | 0.1551             | 0.6812          | False                |
| Mexico City        | 1266    | 79        | 0.0624              | 0.2593                   | 0.2523      | 0.1541             | 0.6962          | False                |
| Zandvoort          | 1365    | 119       | 0.0872              | 0.2518                   | 0.2627      | 0.1929             | 0.4118          | False                |
| Hungaroring        | 1369    | 87        | 0.0636              | 0.2382                   | 0.3243      | 0.2120             | 0.6897          | False                |
| Interlagos         | 1252    | 107       | 0.0855              | 0.2290                   | 0.3275      | 0.2137             | 0.7009          | False                |
| Baku               | 968     | 55        | 0.0568              | 0.2160                   | 0.2137      | 0.1842             | 0.2545          | False                |
| Monza              | 976     | 57        | 0.0584              | 0.1949                   | 0.2389      | 0.1419             | 0.7544          | False                |
| Miami              | 559     | 28        | 0.0501              | 0.1924                   | 0.1017      | 0.0968             | 0.1071          | False                |
| Montreal           | 1349    | 174       | 0.1290              | 0.1922                   | 0.2584      | 0.2347             | 0.2874          | False                |
| Melbourne          | 928     | 144       | 0.1552              | 0.1827                   | 0.1954      | 0.1283             | 0.4097          | False                |
| Silverstone        | 827     | 103       | 0.1245              | 0.1428                   | 0.2816      | 0.1789             | 0.6602          | False                |
| Monte Carlo        | 1425    | 107       | 0.0751              | 0.1245                   | 0.0000      | 0.0000             | 0.0000          | False                |
| Spa-Francorchamps  | 879     | 78        | 0.0887              | 0.1214                   | 0.2297      | 0.1332             | 0.8333          | False                |

## Leakage and evaluation integrity audit

- **Temporal split:** passed; train years are 2023–2024 and holdout year is 2025, using `split_by_season`, not a random lap-level split.
- **Training baseline isolation:** passed; stint medians and the global fallback are calculated from training rows only.
- **Holdout labels for selection:** no use found; grid search and threshold selection in `src/models/pit_lap.py` use race-grouped training CV/OOF only. This evaluator applies the saved threshold and does not choose a new one.
- **Future-derived features:** A3 target columns (`laps_to_next_pit`, `pits_within_3`, `pits_next_lap`) use future pit events by design and are excluded from `A5_FEATURES`. Predictors such as rolling pace, degradation slope, cumulative time, gaps, and undercut threat are computed through the current lap. `race_progress` uses the full race's maximum lap, but is not an A5 model input.
- **Target leakage in predictors:** passed; input feature list contains no A5 target columns.
- **Holdout row filtering:** passed; regression and classification each use their respective non-null target rows from exactly the season-2025 feature frame. Missing predictors are retained and imputed by the saved pipelines, as during training.
- **Saved artifacts:** passed; predictions use the two existing joblib artifacts. No model was trained, overwritten, or modified during this evaluation.

## Circuit interpretation

- Regressor: strongest relative baseline improvement is `Suzuka` (63.64%, n=482); weakest is `Spa-Francorchamps` (-31.26%, n=314).
- Classifier (excluding flagged small samples): highest AP is `Jeddah` (0.4942, n=899, positives=48); lowest AP is `Spa-Francorchamps` (0.1214, n=879, positives=78).

## Limitations and next steps

- This is one independent season of observed team behaviour; season, regulation, and circuit changes can shift the data distribution.
- Pit timing is a noisy behavioural target rather than an optimal strategy label. `laps_to_next_pit` is unavailable when no later in-lap is observed, so the regressor's evaluated subset is selected by having an observed future stop.
- Laps within the same race/driver are correlated. The season holdout protects against random-lap leakage, but confidence intervals should use race-level resampling rather than treating every lap as independent.
- The classifier threshold is stored in the metrics report rather than alongside the model artifact; deployments must keep the threshold and model version paired.
- The simple baseline uses completed historical stints; unseen circuit/compound pairs fall back to a global training median. It cannot condition on race state or strategy context.

Recommended next steps: evaluate additional untouched seasons when available, add race-clustered uncertainty intervals and calibration analysis, retain an explicit model/threshold/data manifest with each artifact, and compare against richer training-only baselines before changing model architecture.

## Generated files

- `regressor_predictions.csv`
- `classifier_predictions.csv`
- `regressor_by_circuit.csv`
- `classifier_by_circuit.csv`
- `classifier_precision_recall.png`
- `classifier_confusion_matrix.png`
