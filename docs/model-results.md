# Actual model evaluation

Generated from the current local saved model metadata. Candidate selection uses validation scores; these are measured held-out test results, not targets or paper-reported scores.

| Task | Selected model | Train / validation / test | Evaluated test rows | Test metrics |
|---|---|---:|---:|---|
| General crop yield | Medium Neural Network | 15,265 / 2,090 / 2,162 | 2,157 | R² 0.7632; MAE 1.2636; normalized MAE 0.5572; coverage 99.77% |
| Coconut yield | Random Forest | 139 / 16 / 17 | 17 | R² 0.6790; MAE 1556.3879; normalized MAE 0.1936; coverage 100.00% |
| Crop recommendation | Random Forest | 1,540 / 330 / 330 | 330 | Accuracy 100.00%; macro F1 1.0000; top-3 accuracy 100.00% |

Regression MAE is in recorded source units; the general and coconut yield scales are not directly comparable. R² is a coefficient of determination, not accuracy.

Recommendation metrics measure the held-out classifier dataset only. A perfect dataset score is not a promise of field suitability.

## Selection and limits

### General crop yield

- Selection metric: `macro_normalized_mae`
- Raw pooled error metrics use source-scale values; not comparable physical units across crops. Model cannot guarantee farm-level yield.

### Coconut yield

- Selection metric: `macro_normalized_mae`
- Raw pooled error metrics use source-scale values; not comparable physical units across crops. Model cannot guarantee farm-level yield.

### Crop recommendation

- Selection metric: `macro_f1`
- Classifier scores are uncalibrated model preferences, not probabilities of agricultural success. Nutrient source units need verification.

