# Diamond High-Value Classification | Semester Project
An-Najah National University · Computer Engineering · Data Mining & Machine Learning

## 1. Goal
Recommend additional appraisal when a diamond is likely to have a recorded price of at least $5,000. False negative (miss high-value) costs 5 units; false positive (unnecessary appraisal) costs 1 unit. These are illustrative assumptions, not measured financial losses. The dataset is historical, not a live pricing service. Nine original predictors plus two engineered predictors meet the 10-feature requirement; engineered features are not independent measurements.


The output is regenerated in `results/` and the model in `models/`. The reference run used Python 3.13 and seed 42. Some tiny differences may occur on another machine. No retraining is required just to open the pre-trained app when dependencies match.


Open http://127.0.0.1:5000 in a browser. Fill in physical measurements and quality grades, then click Predict. Default example: 1 carat, Ideal, G, VS2, depth 61.5, table 57, x/y 6.4 and z 3.94. The reference score was approximately 51.3%; threshold 0.20; action additional appraisal. Stop server with Ctrl+C. Flask is the intended interface; if unavailable, `app.py` uses its built-in HTTP fallback. The reference environment tested the fallback and common prediction logic only, so verify Flask locally after installing dependencies.

## 2. Project structure
- `data/diamonds.csv`: original 53,940-row dataset; `data_dictionary.csv`, provenance.
- `features.py`: price-free engineering, ordinal grades, invalid dimensions converted to missing.
- `knn_scratch.py`: from-scratch NumPy KNN.
- `train.py`: fixed sample, grouped stratified train/validation/test split, preprocessing pipelines, CV, calibration, threshold selection, test metrics, robustness.
- `app.py`: Flask interface and offline HTTP fallback; `test_app.py`: input, prediction and HTTP route tests (when Flask installed).
- `results/`: experiment logs, tables, plots, split indices, verification, predictions, example inputs and HTTP response.
- `models/model.joblib`: frozen selected model (only load this trusted project file).
- `Report.pdf`: eight-page report with measured outputs.

## 3. Experiment workflow
Data audit -> deterministic sample of 15,000 deduplicated records -> feature engineering -> group-stratified splits (~60/20/20) -> training-only 3-fold CV with pipelines -> compare KNN raw and scaled; all vs top 6 -> verify scratch KNN -> tune five classifiers and calibrate on training folds -> choose model and threshold by validation cost -> freeze -> evaluate untouched test -> stress-test copies of test inputs, leaving original test unchanged. The app uses the same features and frozen fitted model.

## 4. Reference results
Selected Logistic Regression, C=10, threshold=0.20. Test accuracy 94.47%, precision 83.19%, recall 99.38%, F1 90.57%, AUC 0.9948; 2037 TN, 161 FP, 5 FN, 797 TP. Cost 186 versus 326 at threshold 0.50. Random Forest had best default accuracy (96.90%) but selection was based on validation cost (205 for Logistic Regression). All scores are measured, not guaranteed future performance. See CSVs for unrounded values.


