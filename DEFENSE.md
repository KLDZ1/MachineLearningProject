# Practical defense guide (English / Arabic)

## What to explain
- Binary classification: تصنيف ثنائي. A diamond is high value (1) if historical price >= $5,000, else standard (0). Price is excluded from input to avoid data leakage (تسريب البيانات).
- Stratified group split: تقريباً 60% تدريب، 20% validation، 20% test. Similar exact feature rows stay in one split. Test is never used for selection.
- StandardScaler: z=(x-mean)/std; mean/std computed from training folds only. Raw KNN actually did slightly better here, because size is strongly predictive; scaling can amplify weaker dimensions. Never claim scaling always improves accuracy.
- Median imputation: fill missing numeric/encoded values with training median. Two engineered features use dimensions; if input dimension missing, derived feature is missing too.
- KNN: distance squared=sum((x_i-q_i)^2); select k nearest, majority vote. For q=(2,2), training (1,1)->0, (2,3)->1, (3,2)->1, (6,6)->0, (0,0)->0. Squared distances 2,1,1,32,8; k=3 gives labels 1,1,0 => class 1; score 2/3, NOT calibrated probability. The actual KNN implementation uses squared distances, stable sorting, class 0 on a vote tie. Complexity O(n*d+n log n) per query with full sort.
- Naive Bayes: class likelihood from conditional Gaussian features; independence assumption weak here because x, y, z, volume and carat correlate.
- Tree: Gini impurity 1-sum(p_i^2). Splits reduce weighted impurity. Small depth may underfit; unrestricted tree can memorize training.
- Random Forest: average many randomized decision trees; reduces variance, still can overfit.
- Logistic Regression: sigmoid(w·x+b), linear log-odds boundary in engineered feature space, C is inverse regularization strength; calibration maps scores using out-of-fold predictions.
- Precision=TP/(TP+FP); recall=TP/(TP+FN); F1 harmonic mean. ROC-AUC measures ranking across thresholds; accuracy is not cost.
- Decision cost=5*FN+FP. Lower threshold increases predicted positives; recall generally rises and precision may fall. At 0.20: cost=5*5+161=186; at 0.50: cost=5*57+41=326. Explain why the lower accuracy is acceptable.
- Robustness: simulate missing cells, measurement noise and changes in recorded weight or grade. Shift tests hold true labels fixed to model measurement drift, not actual physical changes. Missing or shifted inputs are risky; report no promise of real deployment.

## Live defense exercises
Run `python defense_demo.py --k 7 --depth 5 --threshold 0.2` from the activated environment, then rerun `--k 1`, `--k 75`, `--depth 1`, `--depth 20`, `--threshold 0.5`, or `--drop carat`. The demo uses the saved training and validation partitions only. It intentionally does not replace the frozen trained app or access the held-out test. Predict effects before execution, explain observed differences after. Use the raw KNN and scaled KNN control outputs to defend why scaling did not help in this dataset.
