"""Load trusted local artifacts exactly once and serve actual model inference."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.schemas.api import YieldRequest, RecommendationRequest

log = logging.getLogger("smartagri")
TASKS = ("yield_general", "yield_coconut", "recommendation")
YIELD_UNIT = "Recorded source units per cultivated area (physical units not independently verified)"
SCORE_TYPE = "Model probability score; not a calibrated probability of agricultural success"

class UserInputError(ValueError):
    """Invalid or unsupported API input."""

def locate(raw: Path, names: list[str]) -> Path:
    for n in names:
        p=raw/n
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing raw dataset in {raw}: expected one of {names}")

def match_name(value: str, options: list[str], field: str) -> str:
    mapping={str(x).strip().casefold():str(x) for x in options}
    result=mapping.get(value.strip().casefold())
    if result is None:
        raise UserInputError(f"Unsupported {field}: {value!r}. Select a supported value from the API options.")
    return result

def historic_trend(frame: pd.DataFrame) -> list[dict[str, Any]]:
    g=frame.groupby("Crop_Year")["Yield"].agg(["median","size"])
    return [{"year":int(y),"median_yield":float(v["median"]),"records":int(v["size"])} for y,v in g.iterrows()]

def counts(series: pd.Series) -> list[dict]:
    return [{"label":str(k),"records":int(v)} for k,v in series.value_counts().items()]

@dataclass
class Bundle:
    task: str
    metadata: dict
    preprocessor: Any
    estimator: Any
    lock: Lock

    @classmethod
    def load(cls, root: Path, task: str):
        path=root/task
        metadata=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
        if metadata.get("task")!=task:
            raise ValueError(f"Incorrect metadata for {task}")
        kind=metadata["model_kind"]
        expected="model.keras" if kind=="keras" else "model.joblib"
        if metadata.get("model_file")!=expected or metadata.get("preprocessor_file")!="preprocessor.joblib":
            raise ValueError(f"Unrecognized saved artifact layout for {task}")
        preprocessor=joblib.load(path/"preprocessor.joblib")
        if kind=="keras":
            import tensorflow as tf
            estimator=tf.keras.models.load_model(path/expected,compile=False)
        elif kind in {"sklearn","median"}:
            estimator=joblib.load(path/expected)
        else:
            raise ValueError(f"Unsupported model kind {kind}")
        log.info("Loaded %s: %s",task,metadata["selected_model"])
        return cls(task,metadata,preprocessor,estimator,Lock())

    def category_values(self, field: str) -> list[str]:
        if self.task=="recommendation":
            return []
        cols=[c for c in ("Crop","Season","State") if c in self.metadata["source_features"]]
        if field not in cols:
            return []
        encoder=self.preprocessor.named_transformers_["categorical"].named_steps["encoder"]
        return sorted(str(v) for v in encoder.categories_[cols.index(field)])

    def out_of_range(self, values: dict) -> list[str]:
        warnings=[]
        for key,bounds in self.metadata.get("training_numeric_ranges",{}).items():
            if key in values and not (bounds["min"] <= float(values[key]) <= bounds["max"]):
                warnings.append(f"{key} is outside its training range ({bounds['min']:.3g}–{bounds['max']:.3g}); prediction is extrapolative.")
        return warnings

    def transform(self, values: dict) -> np.ndarray:
        features=self.metadata["source_features"]
        raw=pd.DataFrame([{f:values[f] for f in features}],columns=features)
        matrix=self.preprocessor.transform(raw).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Preprocessing produced invalid values")
        return matrix

    def predict_yield(self, values: dict, crop: str) -> float:
        kind=self.metadata["model_kind"]
        if kind=="median":
            val=float(self.estimator["medians"].get(crop,self.estimator["fallback"]))
        else:
            x=self.transform(values)
            with self.lock:
                if kind=="keras":
                    raw=float(np.asarray(self.estimator(x,training=False)).reshape(-1)[0])
                else:
                    raw=float(np.asarray(self.estimator.predict(x)).reshape(-1)[0])
            with np.errstate(over="raise",invalid="raise"):
                val=float(np.expm1(max(raw,0.0)))
        if not np.isfinite(val) or val<0:
            raise ValueError("Invalid output from trained yield model")
        return val

    def recommend(self, values: dict) -> list[dict]:
        x=self.transform(values)
        with self.lock:
            probs=np.asarray(self.estimator.predict_proba(x)[0],dtype=float)
            labels=self.estimator.classes_
        if not np.isfinite(probs).all() or not np.isclose(probs.sum(),1.0):
            raise ValueError("Classifier returned invalid probabilities")
        indices=np.argsort(-probs,kind="stable")[:3]
        ranges=self.metadata.get("training_conditions_by_crop",{})
        return [{"crop":str(labels[i]),"score":float(probs[i]),"training_conditions":ranges.get(str(labels[i]),{})} for i in indices]

class SmartAgriService:
    def __init__(self, model_dir: Path, raw_dir: Path):
        self.bundles={task:Bundle.load(model_dir,task) for task in TASKS}
        yield_path=locate(raw_dir,["yield.csv","crop_yield.csv"])
        recommendation_path=locate(raw_dir,["recommendation.csv","Crop_Recommendation.csv"])
        self.history=pd.read_csv(yield_path)
        self.recommendation_data=pd.read_csv(recommendation_path)
        for col in ("Crop","State","Season"):
            self.history[col]=self.history[col].str.strip()
        self.recommendation_data["label"]=self.recommendation_data["label"].str.strip()
        self.yield_crops=sorted(set(self.bundles["yield_general"].metadata["trained_crops"]) |
                                set(self.bundles["yield_coconut"].metadata["trained_crops"]))
        self.historical_crops=sorted(self.history.Crop.unique().tolist())
        self.recommendation_crops=sorted(self.bundles["recommendation"].metadata["classes"])
        self.states=sorted(self.history.State.unique().tolist())
        self.seasons=sorted(self.history.Season.unique().tolist())

    def yield_bundle(self, crop: str) -> Bundle:
        return self.bundles["yield_coconut" if crop=="Coconut" else "yield_general"]

    def crop_options(self) -> dict:
        return {"yield_crops":self.yield_crops,"recommendation_crops":self.recommendation_crops,
                "historical_crops":self.historical_crops}

    def location_options(self, crop: str | None = None, state: str | None = None) -> dict:
        if crop:
            crop=match_name(crop,self.yield_crops,"crop")
            b=self.yield_bundle(crop)
            states=b.category_values("State")
            seasons=b.category_values("Season")
            subset=self.history[(self.history.Crop==crop)&(self.history.Crop_Year<=2015)]
            # Keep all trained state/season options, expose observed pairs separately.
            pairs={str(s):sorted(g.Season.unique().tolist()) for s,g in subset.groupby("State")}
        else:
            b=self.bundles["yield_general"]
            states=sorted(set(b.category_values("State"))|set(self.bundles["yield_coconut"].category_values("State")))
            seasons=sorted(set(b.category_values("Season"))|set(self.bundles["yield_coconut"].category_values("Season")))
            pairs={}
        if state:
            state=match_name(state,states,"state")
            if state in pairs:
                seasons=pairs[state]
        bounds=b.metadata["training_numeric_ranges"]
        return {"states":states,"seasons":seasons,
            "data_year_min":int(self.history.Crop_Year.min()),"data_year_max":int(self.history.Crop_Year.max()),
            "training_year_min":int(bounds["Crop_Year"]["min"]),"training_year_max":int(bounds["Crop_Year"]["max"]),
            "training_ranges":bounds,"crop_state_seasons":pairs}

    def predict(self, req: YieldRequest) -> dict:
        crop=match_name(req.crop,self.yield_crops,"crop")
        b=self.yield_bundle(crop)
        state=match_name(req.state,b.category_values("State"),"state")
        season=match_name(req.season,b.category_values("Season"),"season")
        values={"Crop":crop,"Crop_Year":req.year,"Season":season,"State":state,
                "Area":req.area,"Annual_Rainfall":req.annual_rainfall}
        warnings=b.out_of_range(values)
        matched=self.history[(self.history.Crop==crop)&(self.history.State==state)&(self.history.Season==season)]
        training_end=int(b.metadata["training_numeric_ranges"]["Crop_Year"]["max"])
        if matched[matched.Crop_Year<=training_end].empty:
            warnings.append("This crop/state/season combination was not observed in training; estimate is unreliable.")
        if req.year>int(self.history.Crop_Year.max()):
            warnings.append("Requested year is beyond dataset coverage (2020); this is a scenario estimate, not a validated future forecast.")
        prior=matched[matched.Crop_Year<req.year]
        historical=None
        if not prior.empty:
            historical={"median_yield":float(prior.Yield.median()),"records":len(prior),
                        "first_year":int(prior.Crop_Year.min()),"last_year":int(prior.Crop_Year.max()),
                        "trend":historic_trend(prior)}
        else:
            warnings.append("No earlier historical records for the selected crop/state/season.")
        warnings.append("Recorded yield units are crop-specific and not independently verified. Regional observations may not represent an individual farm.")
        return {"crop":crop,"state":state,"season":season,"year":req.year,
                "predicted_yield":b.predict_yield(values,crop),"unit":YIELD_UNIT,
                "model":b.metadata["selected_model"],"model_task":b.task,
                "historical":historical,"warnings":warnings}

    def recommend(self, req: RecommendationRequest) -> dict:
        b=self.bundles["recommendation"]
        values=req.model_dump()
        warnings=b.out_of_range(values)
        warnings += ["Nitrogen, phosphorus and potassium must use the dataset's original scale; a field-test unit conversion has not been verified.",
                     "Scores express model preference among the 22 learned classes, not guaranteed suitability or yield. The ranges shown are training-data observations, not prescriptions."]
        return {"recommendations":b.recommend(values),"model":b.metadata["selected_model"],
                "score_type":SCORE_TYPE,"warnings":warnings}

    def analytics(self, crop=None, state=None, season=None) -> dict:
        crop=match_name(crop,self.historical_crops,"crop") if crop else str(self.history.Crop.value_counts().idxmax())
        if state: state=match_name(state,self.states,"state")
        if season: season=match_name(season,self.seasons,"season")
        filtered=self.history[self.history.Crop==crop].copy()
        if state: filtered=filtered[filtered.State==state]
        if season: filtered=filtered[filtered.Season==season]
        def grouped(col):
            g=filtered.groupby(col).agg(median_yield=("Yield","median"),
                median_production=("Production","median"),records=("Yield","size")).sort_values("records",ascending=False)
            return [{"label":str(k),"median_yield":float(v.median_yield),
                     "median_production":float(v.median_production),"records":int(v.records)} for k,v in g.iterrows()]
        return {"total_yield_records":len(self.history),"total_recommendation_records":len(self.recommendation_data),
                "unique_crops":len(self.historical_crops),"unique_locations":len(self.states),
                "year_min":int(self.history.Crop_Year.min()),"year_max":int(self.history.Crop_Year.max()),
                "crop":crop,"state":state,"season":season,"filtered_records":len(filtered),"unit":YIELD_UNIT,
                "trends":historic_trend(filtered),"crops":counts(self.history.Crop),
                "state_coverage":counts(self.history.State),"season_coverage":counts(self.history.Season),
                "regions":grouped("State"),"seasons":grouped("Season"),
                "recommendation_balance":counts(self.recommendation_data.label),
                "warnings":["Yield and production statistics are medians within a selected crop; unlike crop units are not pooled.",
                            "Coverage charts count dataset records, not harvest quantity or number of farms."]}

    def model_performance(self) -> dict:
        keys=("task","selected_model","model_kind","validation_selection_metric","validation_metrics",
              "test_metrics","validation_all_models","test_all_models","split_counts","limits")
        return {"models":[{k:b.metadata[k] for k in keys} for b in self.bundles.values()],
            "note":"Models selected using validation metrics; shown test metrics come from local training artifacts. Raw yield error units are source-scale, and perfect classification test accuracy is not proof of field reliability."}
