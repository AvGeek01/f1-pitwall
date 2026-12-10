# 2026 A5 feature compatibility

- Exact input columns/order: PASS
- Frozen classifier threshold verified from 2025 report: 0.639
- Numeric features use the saved median imputers; categorical features use the saved most-frequent imputers and one-hot encoders.
- Unseen categories are evaluated only because the saved OneHotEncoder explicitly uses `handle_unknown='ignore'`; those values map to an all-zero category block and are flagged in the CSV. No categories are manually remapped.
- Numeric distribution and missing-rate comparisons are against 2023-2024 model-training rows and the 2025 holdout in `feature_compatibility.csv`.

No schema/type compatibility blockers found. This does not imply absence of distribution shift.
