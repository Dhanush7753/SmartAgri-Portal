# Data provenance and model inputs

## Crop yield

Ramesh V and Kumaresan P, Mendeley Data V2, [10.17632/ncw2vbcgnk.2](https://doi.org/10.17632/ncw2vbcgnk.2).
Source page: https://data.mendeley.com/datasets/ncw2vbcgnk/2

The inspected CSV (`data/raw/crop_yield.csv`) contains 19,689 records, 10 columns, 55 crop categories and 30 states/territories, spanning 1997–2020. Exact duplicates and missing cells were absent in the inspected file.

| Column | Use |
|---|---|
| Crop | Categorical predictor |
| Crop_Year | Numerical predictor and chronological split |
| Season | Categorical predictor |
| State | Categorical predictor |
| Area | Cultivated area, source-reported hectares; log-transformed |
| Annual_Rainfall | Scenario rainfall in mm |
| Production | Excluded — near direct relationship with Yield and Area |
| Fertilizer, Pesticide | Excluded — timing and unit concerns |
| Yield | Regression target, source units |

Train on 1997–2015, validate on 2016–2017, test on 2018–2020. Separate coconut because the magnitude of its numerical yield differs markedly. Inputs outside observed training conditions receive warnings. The system does not infer or guarantee real-world future harvests.

## Crop recommendation

Latha and Kumaresan P, Mendeley Data V1, [10.17632/2mht7hz98y.1](https://doi.org/10.17632/2mht7hz98y.1).
Source page: https://data.mendeley.com/datasets/2mht7hz98y/1

The inspected CSV (`data/raw/Crop_Recommendation.csv`) contains 2,200 data rows, eight columns and 22 classes. Seven features: N, P, K, temperature, humidity, pH, rainfall. Class label: `label`. Use the original dataset's N/P/K scale, not an unverified physical unit conversion. Stratified split: 70% training, 15% validation, 15% testing.

## Reproducibility

1. Download the original CSV files from the linked data records. Keep them unchanged in `data/raw/`.
2. Run EDA. SHA-256 digests and row counts are saved in `reports/eda/summary.json` to verify exact source bytes.
3. Run preprocessing and training. They generate fitted preprocessing artifacts, model artifacts, metrics and plots.
4. Do not publish raw files, processed arrays, serialized estimators or row-level predictions in the code repository. Share the source links instead.

IQR audits flag outliers, not automatically delete rare valid observations. The feature preprocessing is fitted exclusively on training rows. Unknown crop labels cannot be predicted by the trained classifiers; a classification score is not an agronomic success probability.
