"""SmartAgri Phase 3: reproducible, leakage-safe preprocessing.

Run from project root: python machine_learning/02_preprocess.py
This step fits preprocessors, not prediction models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
YIELD_FEATURES = ["Crop", "Crop_Year", "Season", "State", "Area", "Annual_Rainfall"]
YIELD_CATEGORIES = ["Crop", "Season", "State"]
YIELD_NUMERIC = ["Crop_Year", "Annual_Rainfall"]
REC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def locate(raw: Path, names: list[str]) -> Path:
    for name in names:
        path = raw / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Expected one of {names} in {raw}")


def check_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def numeric_cast(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="raise")
        if np.isinf(df[column].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite values in {column}")


def normalize_categories(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        df[column] = df[column].str.strip().replace("", np.nan)


def numeric_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def yield_preprocessor(categorical: list[str]) -> ColumnTransformer:
    # Log-transform area (positive-sized land) and then standardize.
    # No user-defined function is serialized, so joblib can reload the artifact.
    area_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    category_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("categorical", category_pipeline, categorical),
        ("numerical", numeric_pipeline(), YIELD_NUMERIC),
        ("area", area_pipeline, ["Area"]),
    ], remainder="drop")


def recommendation_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", numeric_pipeline(), REC_FEATURES),
    ], remainder="drop")


def chronological_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    result = {
        "train": df.loc[df.Crop_Year.between(1997, 2015)].copy(),
        "validation": df.loc[df.Crop_Year.between(2016, 2017)].copy(),
        "test": df.loc[df.Crop_Year.between(2018, 2020)].copy(),
    }
    if sum(map(len, result.values())) != len(df):
        raise ValueError("Unexpected years outside the audited 1997–2020 period")
    if any(part.empty for part in result.values()):
        raise ValueError("A chronological split is empty")
    return result


def stratified_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, holdout = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, stratify=holdout["label"], random_state=SEED
    )
    return {"train": train.copy(), "validation": validation.copy(), "test": test.copy()}


def assert_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    identifiers = {name: set(part.index) for name, part in splits.items()}
    names = list(identifiers)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            if identifiers[name].intersection(identifiers[other]):
                raise AssertionError(f"Overlapping records in {name} and {other}")


def training_iqr_report(train: pd.DataFrame, columns: list[str], group: str, out: Path) -> None:
    """Compute within-class/crop training-only IQR flags; never drop rows here."""
    rows = []
    for category, part in train.groupby(group, dropna=False):
        for col in columns:
            values = part[col].dropna()
            if len(values) < 4:
                continue
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            flags = ((values < lower) | (values > upper)).sum()
            rows.append({"group": category, "column": col, "n": len(values),
                         "lower": lower, "upper": upper, "flagged": int(flags)})
    pd.DataFrame(rows, columns=["group","column","n","lower","upper","flagged"]).to_csv(out, index=False)


def prepare_task(name: str, splits: dict[str, pd.DataFrame],
                 preprocessor: ColumnTransformer, features: list[str],
                 target: str, categories: list[str], out: Path,
                 is_regression: bool) -> dict:
    assert_disjoint(splits)
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    train = splits["train"]
    # Fit on train exclusively; never fit on validation/test.
    preprocessor.fit(train[features])
    joblib.dump(preprocessor, directory / "preprocessor.joblib")
    feature_names = preprocessor.get_feature_names_out().tolist()
    summary = {
        "task": name,
        "source_features": features,
        "model_features": feature_names,
        "transformed_feature_count": len(feature_names),
        "target": target,
        "target_representation": "raw recorded yield" if is_regression else "string crop label",
        "split_counts": {},
        "unseen_categories": {},
        "training_numeric_ranges": {},
        "sklearn_version": sklearn.__version__,
    }
    for col in features:
        if pd.api.types.is_numeric_dtype(train[col]):
            summary["training_numeric_ranges"][col] = {
                "min": float(train[col].min()),
                "max": float(train[col].max()),
            }
    for category in categories:
        summary["unseen_categories"][category] = {}
        known = set(train[category].dropna().unique())
        for split in ["validation", "test"]:
            unseen = sorted(set(splits[split][category].dropna().unique()) - known)
            summary["unseen_categories"][category][split] = unseen
    for split, part in splits.items():
        x = preprocessor.transform(part[features]).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite transformed values in {name}/{split}")
        y = (part[target].to_numpy(dtype=np.float64) if is_regression
             else part[target].astype(str).to_numpy(dtype=str))
        if x.shape[1] != len(feature_names) or len(x) != len(y):
            raise AssertionError("Inconsistent feature or row count")
        part[features + [target]].to_csv(directory / f"{split}.csv", index=False)
        np.save(directory / f"X_{split}.npy", x, allow_pickle=False)
        np.save(directory / f"y_{split}.npy", y, allow_pickle=False)
        summary["split_counts"][split] = len(part)
    group = "Crop" if is_regression else "label"
    iqr_cols = ["Annual_Rainfall", "Area", "Yield"] if is_regression else REC_FEATURES
    # Coconut split still retains Crop in the source frame for diagnostics,
    # even though the constant crop field is not an inference feature.
    training_iqr_report(train, iqr_cols, group, directory / "training_iqr_flags.csv")
    if name == "recommendation":
        summary["class_counts_by_split"] = {
            split: {str(k): int(v) for k,v in part[target].value_counts().sort_index().items()}
            for split, part in splits.items()}
    elif "Crop" in features:
        summary["trained_crops"] = sorted(train["Crop"].dropna().unique().tolist())
    (directory / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{name}: train={len(train):,}, validation={len(splits['validation']):,}, "
          f"test={len(splits['test']):,}, features={len(feature_names)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yield-file", type=Path)
    parser.add_argument("--recommendation-file", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    yp = args.yield_file or locate(raw, ["yield.csv", "crop_yield.csv"])
    rp = args.recommendation_file or locate(raw, ["recommendation.csv", "Crop_Recommendation.csv"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # Load raw CSVs and enforce the actual Phase 2 schema.
    y = pd.read_csv(yp)
    r = pd.read_csv(rp)
    check_columns(y, YIELD_FEATURES + ["Yield"], yp.name)
    check_columns(r, REC_FEATURES + ["label"], rp.name)
    normalize_categories(y, YIELD_CATEGORIES)
    normalize_categories(r, ["label"])
    numeric_cast(y, YIELD_NUMERIC + ["Area", "Yield"])
    numeric_cast(r, REC_FEATURES)

    y_before, r_before = len(y), len(r)
    y = y.drop_duplicates().copy()
    r = r.drop_duplicates().copy()
    if (y["Crop"].isna().any() or y["Crop_Year"].isna().any()
        or y["Yield"].isna().any() or y["Yield"].lt(0).any()
        or y["Area"].le(0).any() or y["Annual_Rainfall"].lt(0).any()):
        raise ValueError("Invalid crop, year, target, area or rainfall; audit before training")
    if y.duplicated(["Crop","Crop_Year","State","Season"]).any():
        raise ValueError("Duplicate yield observation keys; resolve before splitting")
    if r["label"].isna().any():
        raise ValueError("Missing recommendation label; audit before training")
    if r.duplicated(REC_FEATURES).any():
        raise ValueError("Duplicate recommendation inputs; inspect related samples before splitting")
    if ((r[["N","P","K","rainfall"]]<0).any().any() or
        (~r["ph"].dropna().between(0,14)).any() or
        (~r["humidity"].dropna().between(0,100)).any()):
        raise ValueError("Invalid soil or climate input; audit before training")

    # Coconut has drastically different numeric yield scale; separate it.
    general = y.loc[y["Crop"].ne("Coconut")].copy()
    coconut = y.loc[y["Crop"].eq("Coconut")].copy()
    general_features = YIELD_FEATURES
    coconut_features = [c for c in YIELD_FEATURES if c != "Crop"]
    summary = {
        "source_sha256": {
            "yield": hashlib.sha256(yp.read_bytes()).hexdigest(),
            "recommendation": hashlib.sha256(rp.read_bytes()).hexdigest()
        },
        "removed_exact_duplicates": {"yield": y_before-len(y), "recommendation": r_before-len(r)},
        "removed_global_outliers": 0,
        "yield_excluded_predictors": ["Production", "Fertilizer", "Pesticide"],
        "yield_split_periods": {"train":[1997,2015],"validation":[2016,2017],"test":[2018,2020]},
        "recommendation_split_fractions": [0.70,0.15,0.15],
        "random_seed": SEED,
        "tasks": {}
    }
    summary["tasks"]["yield_general"] = prepare_task(
        "yield_general", chronological_split(general),
        yield_preprocessor(YIELD_CATEGORIES), general_features, "Yield",
        YIELD_CATEGORIES, out, True)
    summary["tasks"]["yield_coconut"] = prepare_task(
        "yield_coconut", chronological_split(coconut),
        yield_preprocessor(["Season","State"]), coconut_features, "Yield",
        ["Season","State"], out, True)
    summary["tasks"]["recommendation"] = prepare_task(
        "recommendation", stratified_split(r), recommendation_preprocessor(),
        REC_FEATURES, "label", [], out, False)
    (out/"preprocessing_summary.json").write_text(json.dumps(summary,indent=2), encoding="utf-8")
    print("Preprocessing completed. No models trained yet.")
    print(f"Artifacts saved to {out.resolve()}")


if __name__ == "__main__":
    main()
