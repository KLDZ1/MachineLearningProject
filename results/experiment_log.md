# Actual experiment log
All measured results are in CSV files. Training took 40.13 seconds in the reference environment.
- Data acquisition: UCI Spambase download was blocked by network DNS, so the project uses an available documented real dataset (ggplot2 diamonds). No Spambase scores were generated.
- Baseline: majority negative; test accuracy 73.27%, no positives detected; rejected.
- Raw KNN k=7: CV F1 0.9154. Scaled KNN k=7: 0.9087 (slightly worse). Top-six scaled: 0.8719 (worse); keep all features for final classifier comparisons. This is a failed improvement, not a result to hide.
- KNN, Naive Bayes, Decision Tree, Random Forest and Logistic Regression grid trials: see cv_trials.csv, including all non-winning settings. Depth 1 underfits, unrestricted tree overfits. KNN scratch verification 300/300 matches; no boundary ties in sample.
- All five model families calibrated using training-fold predictions. Validation threshold trials (0.01..0.99) logged in threshold_trials.csv. Logistic Regression C=10, t=0.20 minimized cost (205). Test then evaluated once for the frozen design.
- Stress tests: missing inputs, noise, upward carat drift and downward grade drift all increased cost; grade drift most damaging (701 vs 186 clean). See robustness.csv.
- Interface: Flask missing and external downloads unavailable in reference environment; common logic and HTTP GET/POST tested using fallback. Run test_app.py with Flask installed on the student PC to verify actual Flask routes. See app_test.log.
