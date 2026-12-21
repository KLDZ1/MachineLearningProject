# Diamond High-Value Classification | Semester Project
An-Najah National University · Computer Engineering · Data Mining & Machine Learning

## 1. Goal
Recommend additional appraisal when a diamond is likely to have a recorded price of at least $5,000. False negative (miss high-value) costs 5 units; false positive (unnecessary appraisal) costs 1 unit. These are illustrative assumptions, not measured financial losses. The dataset is historical, not a live pricing service. Nine original predictors plus two engineered predictors meet the 10-feature requirement; engineered features are not independent measurements.

## 2. Windows setup (PowerShell in VS Code)
1. Extract the ZIP into a directory (e.g. `C:\Projects\diamond_project`). Open that directory using File > Open Folder in VS Code. Install Python 3.13 64-bit and the VS Code Python extension if needed.
2. Open Terminal > New Terminal. Run each line:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Reproduce all experiments (original CSV already included):

```powershell
$env:OMP_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="2"
.\.venv\Scripts\python.exe train.py
```

The output is regenerated in `results/` and the model in `models/`. The reference run used Python 3.13 and seed 42. Some tiny differences may occur on another machine. No retraining is required just to open the pre-trained app when dependencies match.
4. Verify the application:

```powershell
.\.venv\Scripts\python.exe test_app.py
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 in a browser. Fill in physical measurements and quality grades, then click Predict. Default example: 1 carat, Ideal, G, VS2, depth 61.5, table 57, x/y 6.4 and z 3.94. The reference score was approximately 51.3%; threshold 0.20; action additional appraisal. Stop server with Ctrl+C. Flask is the intended interface; if unavailable, `app.py` uses its built-in HTTP fallback. The reference environment tested the fallback and common prediction logic only, so verify Flask locally after installing dependencies.
5. Linux/macOS: use `python3.13 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `.venv/bin/python train.py`, and `.venv/bin/python app.py`.

## 3. Project structure
- `data/diamonds.csv`: original 53,940-row dataset; `data_dictionary.csv`, provenance.
- `features.py`: price-free engineering, ordinal grades, invalid dimensions converted to missing.
- `knn_scratch.py`: from-scratch NumPy KNN.
- `train.py`: fixed sample, grouped stratified train/validation/test split, preprocessing pipelines, CV, calibration, threshold selection, test metrics, robustness.
- `app.py`: Flask interface and offline HTTP fallback; `test_app.py`: input, prediction and HTTP route tests (when Flask installed).
- `results/`: experiment logs, tables, plots, split indices, verification, predictions, example inputs and HTTP response.
- `models/model.joblib`: frozen selected model (only load this trusted project file).
- `Technical_Report.pdf`: eight-page report with measured outputs.
- `DEFENSE.md`: practical defense notes and modification exercises.
- `CONTRIBUTIONS.md`: fill with real contributions; AI disclosure included.
- `.git/`: actual scaffold development history; `GIT_HISTORY.txt`: readable export. This is AI-authored scaffold history, not evidence of student work.

## 4. Experiment workflow
Data audit -> deterministic sample of 15,000 deduplicated records -> feature engineering -> group-stratified splits (~60/20/20) -> training-only 3-fold CV with pipelines -> compare KNN raw and scaled; all vs top 6 -> verify scratch KNN -> tune five classifiers and calibrate on training folds -> choose model and threshold by validation cost -> freeze -> evaluate untouched test -> stress-test copies of test inputs, leaving original test unchanged. The app uses the same features and frozen fitted model.

## 5. Reference results
Selected Logistic Regression, C=10, threshold=0.20. Test accuracy 94.47%, precision 83.19%, recall 99.38%, F1 90.57%, AUC 0.9948; 2037 TN, 161 FP, 5 FN, 797 TP. Cost 186 versus 326 at threshold 0.50. Random Forest had best default accuracy (96.90%) but selection was based on validation cost (205 for Logistic Regression). All scores are measured, not guaranteed future performance. See CSVs for unrounded values.

## 6. Submission and verification
Run training and Flask locally, capture your own screenshots and understand the code. Review all CSVs; do not use the test set for subsequent model/threshold design. Use validation only for defense exercises. If you modify the training policy, report that it is a new experiment and do not claim a previously viewed test set is untouched for the new choices. Add actual names and IDs to the report or cover sheet; fill in contributions honestly. If working as a team, each member should commit their own work. `git log --oneline` displays the existing history; `git add .`, `git commit -m "Describe actual change"` records your own work. The brief requires AI disclosure and independent defense. No fabricated student contributions or screenshots are included.

To rebuild the reference report PDF after reproducing the original experiment, run `python make_report.py`. Narrative interpretation is specific to the reference run; update it if you change experiment settings.
