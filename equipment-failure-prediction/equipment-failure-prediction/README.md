# Equipment Failure Prediction (Traditional ML)

Binary classification of machine failure: Logistic Regression vs Random Forest.

## Dataset
AI4I 2020 Predictive Maintenance, UCI ML Repository #601 (S. Matzka, 2020, CC BY 4.0).
10,000 rows, 339 failures (3.39%), no missing values or duplicates. The data is synthetic.

## Run
    pip install -r requirements.txt
    cd notebooks && jupyter notebook analysis.ipynb

## Preprocessing
- Removed identifiers (UDI, Product ID).
- Removed TWF, HDF, PWF, OSF, RNF: these failure-mode flags describe the failure itself, so using them is target leakage.
- Stratified 80/20 split (68 failures in test). Scaling and encoding are fitted on training data only.

### Feature engineering
| Feature | Formula | Reason |
|---|---|---|
| temperature_difference | process - air temperature | poor heat dissipation |
| power_W | torque x rpm x 2π/60 | abnormal mechanical power |
| wear_torque | tool wear x torque | overstrain of a worn tool |

5-fold cross-validation on training data, default Random Forest: recall rose from 0.450 to 0.815 and F1 from 0.589 to 0.887 with these features.

## Test results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | False alarms | Missed |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.858 | 0.179 | 0.882 | 0.298 | 0.939 | 0.430 | 275 | 8 |
| Random Forest (default) | 0.992 | 0.964 | 0.779 | 0.862 | 0.967 | 0.886 | 2 | 15 |
| Random Forest (tuned) | 0.992 | 0.964 | 0.794 | 0.871 | 0.982 | 0.895 | 2 | 14 |

## Interpretation
- Logistic Regression catches more failures (60 of 68) but raises 275 false alarms: only about 18% of its alerts are real.
- The tuned Random Forest catches 54 of 68 with only 2 false alarms. It is the recommended model.
- If a missed failure were far more expensive than an inspection, the alert threshold should be lowered. Choose it on validation data, not on the test set.
- A model that always predicts "no failure" scores 96.6% accuracy, so precision, recall, F1 and PR-AUC matter more.
- Random Forest relies most on wear_torque, power_W, rotational speed, torque and temperature_difference. Failures depend on combinations and two-sided limits, which a linear model cannot represent well.
- Logistic Regression is easier to explain, but torque, speed and power are correlated, so do not read its individual coefficients as causes.

## Overfitting analysis
| Model | Train F1 | CV F1 | Test F1 | Train - Test |
|---|---|---|---|---|
| Logistic Regression | 0.276 | 0.271 | 0.298 | -0.021 |
| Random Forest (default) | 1.000 | 0.887 | 0.862 | 0.138 |
| Random Forest (tuned) | 0.943 | 0.891 | 0.871 | 0.073 |

- Logistic Regression does not overfit; it underfits.
- The default forest memorises the training data (F1 = 1.000).
- Tuning by grid search (max_depth=12) reduced the gap from 0.138 to 0.073 without losing CV performance. Some gap remains.

## Limitations and improvements
- Synthetic data, generated partly from physical rules that resemble the engineered features, so real-world performance is likely to be lower.
- Only 68 test failures: small differences (default vs tuned: one failure) are not meaningful.
- Random failures (RNF) cannot be predicted from the sensors.
- Rows are not a time series, so this detects failure conditions rather than forecasting ahead.
- Next steps: threshold tuning by cost, gradient boosting, probability calibration, validation on real machine data.
