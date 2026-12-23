"""SmartAgri Phase 2: reproducible exploratory data analysis; no data is modified."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
YCOLS = ["Crop", "Crop_Year", "Season", "State", "Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"]
RCOLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
YNUM = [c for c in YCOLS if c not in ["Crop", "Season", "State"]]
RNUM = RCOLS[:-1]


def locate(raw_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = raw_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No dataset found in {raw_dir}; expected one of {candidates}")


def load_csv(path: Path, required: list[str], numeric: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    for col in numeric:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{path.name}: {col} must be numeric; inspect invalid values.")
    return df


def base_audit(df: pd.DataFrame, path: Path, name: str, out: Path) -> dict:
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "unique_values": df.nunique(),
    })
    summary.to_csv(out / f"{name}_column_audit.csv", index_label="column")
    df.describe(include="all").T.to_csv(out / f"{name}_descriptive_statistics.csv", index_label="column")
    # Global flags for investigation only, NOT a removal rule.
    num = df.select_dtypes(include="number")
    q1, q3 = num.quantile(.25), num.quantile(.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = ((num < lower) | (num > upper)).sum()
    pd.DataFrame({"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper, "flagged": flagged, "flagged_pct": flagged / len(df) * 100}).to_csv(out/f"{name}_iqr_audit.csv", index_label="column")
    return {
        "filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(df),
        "columns": df.shape[1],
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
        "global_iqr_flags": {k:int(v) for k,v in flagged.items()},
    }


def save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def histograms(df, columns, out, name, log_columns=()):
    fig, axes = plt.subplots((len(columns)+2)//3, 3, figsize=(13, 3.3*((len(columns)+2)//3)))
    for ax, c in zip(axes.ravel(), columns):
        vals=df[c].dropna()
        transform = c in log_columns and (vals >= 0).all()
        x = np.log1p(vals) if transform else vals
        sns.histplot(x, bins=28, color="#21825a", ax=ax)
        ax.set_title(c)
        ax.set_xlabel(f"log(1 + {c})" if transform else c)
        ax.set_ylabel("Records")
    for ax in axes.ravel()[len(columns):]: ax.set_visible(False)
    fig.suptitle("Feature distributions", fontsize=16, y=1.02)
    fig.tight_layout()
    save(fig, out, name)


def corr_plot(df, cols, out, name, title):
    fig, ax = plt.subplots(figsize=(9,7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title(title, pad=16)
    fig.tight_layout()
    save(fig,out,name)


def boxplots(df, cols, out, name, logs=()):
    fig, axes = plt.subplots((len(cols)+2)//3,3,figsize=(12, 2.8*((len(cols)+2)//3)))
    for ax,c in zip(axes.ravel(),cols):
        x=df[c].dropna()
        log=c in logs and (x>=0).all()
        sns.boxplot(x=np.log1p(x) if log else x, ax=ax, color="#94c9a9", fliersize=2)
        ax.set_title(c)
        ax.set_xlabel(f"log(1 + {c})" if log else c)
    for ax in axes.ravel()[len(cols):]: ax.set_visible(False)
    fig.suptitle("Outlier visualization (not a deletion rule)", y=1.02, fontsize=15)
    fig.tight_layout()
    save(fig,out,name)


def yield_analysis(df, out):
    y=df.copy()
    for c in ["Crop","Season","State"]: y[c]=y[c].str.strip()
    area_ok=y.Area.gt(0)
    z=y.loc[area_ok].copy()
    z["production_per_area"]=z.Production/z.Area
    z["fertilizer_per_area"]=z.Fertilizer/z.Area
    z["pesticide_per_area"]=z.Pesticide/z.Area
    # Diagnose the relationship, not use it as a prediction feature.
    rate_stats=z.groupby("Crop_Year")[["fertilizer_per_area","pesticide_per_area"]].agg(["min","max","median","std"])
    rate_stats.to_csv(out/"yield_input_rates_by_year.csv")
    crop_stats=y.groupby("Crop").agg(records=("Yield","size"), median_raw_yield=("Yield","median"), mean_raw_yield=("Yield","mean"), min_raw_yield=("Yield","min"), max_raw_yield=("Yield","max"))
    crop_stats.to_csv(out/"yield_by_crop.csv")
    y.groupby(["Crop","Crop_Year"]).agg(records=("Yield","size"),median_raw_yield=("Yield","median")).to_csv(out/"yield_by_crop_year.csv")
    y.groupby(["Crop","State"]).agg(records=("Yield","size"),median_raw_yield=("Yield","median")).to_csv(out/"yield_by_crop_state.csv")
    y.groupby(["Crop","Season"]).agg(records=("Yield","size"),median_raw_yield=("Yield","median")).to_csv(out/"yield_by_crop_season.csv")
    counts=y.Crop_Year.value_counts().sort_index()
    counts.rename("records").to_csv(out/"yield_year_counts.csv")
    # Do not pool yield/production across crops with unverified unit conventions.
    fig,ax=plt.subplots(figsize=(12,4.4))
    ax.bar(counts.index,counts.values,color="#21825a")
    ax.set(title="Dataset coverage by year",ylabel="Records",xlabel="Year")
    ax.tick_params(axis="x",labelrotation=45)
    ax.set_xticks(counts.index)
    fig.tight_layout();save(fig,out,"01_yield_year_coverage.png")
    fig,ax=plt.subplots(figsize=(10,6))
    top=y.Crop.value_counts().head(15).sort_values()
    ax.barh(top.index,top.values,color="#21825a")
    ax.set(title="Most represented crops",xlabel="Records")
    fig.tight_layout();save(fig,out,"02_yield_crop_counts.png")
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    regions=y.State.value_counts().head(15).sort_values()
    axes[0].barh(regions.index,regions.values,color="#21825a")
    axes[0].set(title="Top states by observations",xlabel="Records")
    seasons=y.Season.value_counts().sort_values()
    axes[1].barh(seasons.index,seasons.values,color="#d39b4d")
    axes[1].set(title="Season coverage",xlabel="Records")
    fig.tight_layout();save(fig,out,"03_yield_state_season_coverage.png")
    # Three individual crop panels on independent axes; no cross-crop comparisons.
    selected=[c for c in ["Rice","Maize","Coconut"] if c in set(y.Crop)]
    if not selected: selected=y.Crop.value_counts().head(3).index.tolist()
    fig,axes=plt.subplots(len(selected),1,figsize=(11,3.0*len(selected)),squeeze=False)
    for c,ax in zip(selected,axes.ravel()):
        g=y.loc[y.Crop.eq(c)].groupby("Crop_Year").Yield.median()
        ax.plot(g.index,g.values,marker="o",ms=4,color="#21825a")
        ax.set(title=f"{c}: median recorded yield by year",xlabel="Year",ylabel="Raw yield units")
        ax.grid(alpha=.23)
    fig.tight_layout();save(fig,out,"04_within_crop_yield_trends.png")
    histograms(y,YNUM,out,"05_yield_distributions.png",["Area","Production","Fertilizer","Pesticide","Yield"])
    corr_plot(y,YNUM,out,"06_yield_correlation.png","Yield dataset: Pearson correlation")
    boxplots(y,YNUM,out,"07_yield_boxplots.png",["Area","Production","Fertilizer","Pesticide","Yield"])
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for ax,c in zip(axes,["fertilizer_per_area","pesticide_per_area"]):
        g=z.groupby("Crop_Year")[c].median()
        ax.plot(g.index,g.values,marker="o",color="#21825a")
        ax.set_ylabel(c.replace("_"," "))
        ax.grid(alpha=.25)
    axes[0].set_title("Median input / area ratios by year (source units)")
    axes[-1].set_xlabel("Year")
    fig.tight_layout();save(fig,out,"08_yield_input_rates.png")
    tr=y[y.Crop_Year.between(1997,2015)]
    va=y[y.Crop_Year.between(2016,2017)]
    te=y[y.Crop_Year.between(2018,2020)]
    coconut=y.Crop.eq("Coconut")
    overall_ss=((y.Yield-y.Yield.mean())**2).sum()
    return {
       "year_min":int(y.Crop_Year.min()),"year_max":int(y.Crop_Year.max()),
       "crops":int(y.Crop.nunique()),"states_or_territories":int(y.State.nunique()),"seasons":int(y.Season.nunique()),
       "records_by_year":{str(k):int(v) for k,v in counts.items()},
       "season_counts":{k:int(v) for k,v in y.Season.value_counts().items()},
       "duplicate_crop_year_season_state_keys":int(y.duplicated(["Crop","Crop_Year","Season","State"]).sum()),
       "nonpositive_area":int((~area_ok).sum()),
       "zero_yield":int(y.Yield.eq(0).sum()),
       "yield_median":float(y.Yield.median()),
       "yield_max":float(y.Yield.max()),
       "coconut_rows":int(coconut.sum()),
       "coconut_median":float(y.loc[coconut,"Yield"].median()) if coconut.any() else None,
       "yield_std_all":float(y.Yield.std()),
       "yield_std_excluding_coconut":float(y.loc[~coconut,"Yield"].std()),
       "coconut_share_of_total_squared_target_deviation":float(((y.loc[coconut,"Yield"]-y.Yield.mean())**2).sum()/overall_ss) if overall_ss else None,
       "production_per_area_yield_pearson":float(z[["Yield","production_per_area"]].corr().iloc[0,1]),
       "yearly_fertilizer_per_area_max_std":float(z.groupby("Crop_Year").fertilizer_per_area.std().max()),
       "yearly_pesticide_per_area_max_std":float(z.groupby("Crop_Year").pesticide_per_area.std().max()),
       "proposed_split":{"train":len(tr),"validation":len(va),"test":len(te)},
       "unseen_validation_crops":sorted(set(va.Crop)-set(tr.Crop)),
       "unseen_test_crops":sorted(set(te.Crop)-set(tr.Crop))
    }


def recommendation_analysis(r,out):
    rec=r.copy()
    rec["label"]=rec.label.str.strip()
    classes=rec.label.value_counts().sort_index()
    classes.rename("records").to_csv(out/"recommendation_class_counts.csv")
    rec.groupby("label")[RNUM].agg(["min","median","max"]).to_csv(out/"recommendation_features_by_crop.csv")
    fig,ax=plt.subplots(figsize=(10,7))
    ax.barh(classes.index,classes.values,color="#21825a")
    ax.set(title="Recommendation dataset class balance",xlabel="Records")
    fig.tight_layout();save(fig,out,"09_recommendation_classes.png")
    histograms(rec,RNUM,out,"10_recommendation_distributions.png")
    corr_plot(rec,RNUM,out,"11_recommendation_correlation.png","Recommendation dataset: Pearson correlation")
    boxplots(rec,RNUM,out,"12_recommendation_boxplots.png")
    return {
      "classes":int(rec.label.nunique()),
      "class_counts":{k:int(v) for k,v in classes.items()},
      "duplicate_predictor_rows":int(rec.duplicated(RNUM).sum()),
      "invalid_ph":int((~rec.ph.between(0,14)).sum()),
      "invalid_humidity":int((~rec.humidity.between(0,100)).sum()),
      "negative_nutrients_or_rainfall":int((rec[["N","P","K","rainfall"]]<0).any(axis=1).sum())
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yield-file",type=Path)
    parser.add_argument("--recommendation-file",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"reports"/"eda")
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    raw=ROOT/"data"/"raw"
    yp=args.yield_file or locate(raw,["yield.csv","crop_yield.csv"])
    rp=args.recommendation_file or locate(raw,["recommendation.csv","Crop_Recommendation.csv"])
    sns.set_theme(style="whitegrid",context="notebook")
    y=load_csv(yp,YCOLS,YNUM); r=load_csv(rp,RCOLS,RNUM)
    stats={"yield":base_audit(y,yp,"yield",out),"recommendation":base_audit(r,rp,"recommendation",out)}
    stats["yield"].update(yield_analysis(y,out))
    stats["recommendation"].update(recommendation_analysis(r,out))
    (out/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    for name, entry in stats.items():
        print(f"{name}: {entry['rows']:,} rows x {entry['columns']} columns | missing={entry['missing_cells']} | exact duplicates={entry['exact_duplicates']}")
    print(f"Saved analysis to {out.resolve()}")

if __name__=="__main__":
    main()
