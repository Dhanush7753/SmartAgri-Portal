"""SmartAgri Phases 4–5: train, compare, evaluate and serialize real ML models.

Windows: python machine_learning/03_train_models.py
The default run includes TensorFlow neural networks and takes several minutes.
Use --skip-neural only for a classical-model smoke test.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

# Keep CPU use bounded for laptops.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier,
)
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TASKS = ("yield_general", "yield_coconut", "recommendation")


def load_split(path, split):
    x = np.load(path/f"X_{split}.npy", allow_pickle=False)
    y = np.load(path/f"y_{split}.npy", allow_pickle=False)
    raw = pd.read_csv(path/f"{split}.csv")
    if not (len(x) == len(y) == len(raw)):
        raise ValueError(f"Inconsistent split: {path.name}/{split}")
    return x, y, raw


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def crop_labels(raw, name):
    return raw.Crop.astype(str).to_numpy() if name == "yield_general" else np.repeat("Coconut", len(raw))


def yield_scale(y, crops):
    # Division by training-only, per-crop medians makes error comparisons
    # less sensitive to high-numeric-scale crops. The floor avoids zero division.
    return {str(c): max(float(np.median(np.abs(y[crops == c]))), 0.10)
            for c in np.unique(crops)}


def raw_prediction(model, kind, x, crops):
    if kind == "median":
        med = model["medians"]
        return np.array([med.get(str(c), model["fallback"]) for c in crops], dtype=float)
    if kind == "keras":
        z = np.asarray(model.predict(x, verbose=0, batch_size=512)).reshape(-1)
    else:
        z = np.asarray(model.predict(x)).reshape(-1)
    with np.errstate(over="raise", invalid="raise"):
        result = np.expm1(np.maximum(z.astype(float), 0.0))
    if not np.isfinite(result).all():
        raise ValueError("Model produced non-finite yield")
    return result


def supported_prediction(model, kind, x, crops, scales):
    supported = np.array([c in scales for c in crops], dtype=bool)
    predictions = np.full(len(crops), np.nan, dtype=float)
    if supported.any():
        predictions[supported] = raw_prediction(model, kind, x[supported], crops[supported])
    return predictions


def regression_metrics(actual, pred, crops, scales):
    supported = np.array([c in scales for c in crops], dtype=bool)
    if not supported.any():
        raise ValueError("No known crop labels in evaluation split")
    a, p, c = actual[supported], pred[supported], crops[supported]
    per_crop = []
    for label in np.unique(c):
        mask = c == label
        mae = mean_absolute_error(a[mask], p[mask])
        per_crop.append({"crop": str(label), "rows": int(mask.sum()), "mae_source_units": float(mae),
                         "normalized_mae": float(mae / scales[str(label)])})
    mse = mean_squared_error(a, p)
    rmse = np.sqrt(mse)
    return {
        "r2_raw": float(r2_score(a,p)) if len(a)>1 else None,
        "mae_raw": float(mean_absolute_error(a,p)), "mse_raw":float(mse), "rmse_raw":float(rmse),
        "r2_log1p": float(r2_score(np.log1p(a),np.log1p(p))) if len(a)>1 else None,
        "macro_normalized_mae": float(np.mean([j["normalized_mae"] for j in per_crop])),
        "evaluated_rows": int(supported.sum()),
        "total_rows": len(actual),
        "unsupported_rows": int((~supported).sum()),
        "coverage":float(supported.mean()),
        "unseen_crops": sorted(set(crops[~supported].tolist())),
    }, per_crop


def classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=1, random_state=SEED, n_jobs=2),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=90, max_depth=2, random_state=SEED),
    }


def regressors():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=3.0),
        "Random Forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=3, random_state=SEED, n_jobs=2),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=220, learning_rate=0.06, max_depth=3,
                                                        loss="squared_error", random_state=SEED),
    }


def neural_models(tf, n_features):
    """Three increasingly large dense models; all learn log1p(yield)."""
    for label, widths, dropout, lr in [
        ("Small Neural Network", (64,32), 0.0, 0.001),
        ("Medium Neural Network", (128,64,32), 0.10, 0.001),
        ("Large Neural Network", (256,128,64,32), 0.20, 0.0007),
    ]:
        tf.keras.utils.set_random_seed(SEED)
        layers = [tf.keras.Input(shape=(n_features,))]
        for width in widths:
            layers.append(tf.keras.layers.Dense(width, activation="relu"))
            if dropout:
                layers.append(tf.keras.layers.Dropout(dropout))
        layers.append(tf.keras.layers.Dense(1))
        model = tf.keras.Sequential(layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
        yield label, model


def history_plot(history, title, reports):
    h = pd.DataFrame(history.history)
    slug = title.lower().replace(" ","_")
    h.to_csv(reports/f"{slug}_history.csv", index_label="epoch")
    fig, ax = plt.subplots(figsize=(8,4.3))
    ax.plot(np.arange(1,len(h)+1),h.loss,label="Training")
    ax.plot(np.arange(1,len(h)+1),h.val_loss,label="Validation")
    ax.set(title=f"{title}: MSE of log1p(yield)", xlabel="Epoch", ylabel="Loss")
    ax.legend(); save_plot(fig,reports/f"{slug}_learning_curve.png")


def classification_metrics(model, x, y):
    p = model.predict(x)
    classes = np.asarray(model.classes_)
    probs = model.predict_proba(x)
    top3 = classes[np.argsort(-probs, axis=1)[:, :3]]
    return {
        "accuracy": float(accuracy_score(y,p)),
        "precision_macro": float(precision_score(y,p,average="macro",zero_division=0)),
        "recall_macro": float(recall_score(y,p,average="macro",zero_division=0)),
        "f1_macro": float(f1_score(y,p,average="macro",zero_division=0)),
        "precision_weighted":float(precision_score(y,p,average="weighted",zero_division=0)),
        "recall_weighted":float(recall_score(y,p,average="weighted",zero_division=0)),
        "f1_weighted": float(f1_score(y,p,average="weighted",zero_division=0)),
        "top3_accuracy": float((top3 == y[:,None]).any(axis=1).mean()),
        "evaluated_rows":len(y)
    }


def save_artifact(directory, source, prep_metadata, model, kind, winner, metrics, info):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source/"preprocessor.joblib", directory/"preprocessor.joblib")
    # A run should never leave two candidate model files that could be confused.
    for old in ("model.joblib","model.keras"):
        p=directory/old
        if p.exists():
            p.unlink()
    model_file = "model.keras" if kind=="keras" else "model.joblib"
    if kind == "keras":
        model.save(directory / model_file)
    else:
        joblib.dump(model, directory / model_file)
    payload = {
        **prep_metadata, "selected_model":winner,"model_kind":kind,"model_file":model_file,
        "preprocessor_file":"preprocessor.joblib", "test_metrics":metrics,
        "sklearn_version":sklearn.__version__, **info
    }
    (directory/"metadata.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return payload


def train_yield(name, source, artifact, reports, tf, epochs):
    reports.mkdir(parents=True,exist_ok=True)
    meta=json.loads((source/"metadata.json").read_text(encoding="utf-8"))
    xtr,ytr,rawtr=load_split(source,"train")
    xv,yv,rawv=load_split(source,"validation")
    ctr,cv=crop_labels(rawtr,name),crop_labels(rawv,name)
    scales=yield_scale(ytr,ctr)
    medians={str(c):float(np.median(ytr[ctr==c])) for c in np.unique(ctr)}
    baseline={"medians":medians,"fallback":float(np.median(ytr))}
    candidates={"Historical crop median": ("median",baseline)}
    fitted_seconds={"Historical crop median":0.0}
    ztr=np.log1p(ytr)
    zv=np.log1p(yv)
    for label,model in regressors().items():
        start=time.perf_counter()
        model.fit(xtr.astype(np.float64) if label == "Linear Regression" else xtr,ztr)
        candidates[label]=("sklearn",model)
        fitted_seconds[label]=round(time.perf_counter()-start,2)
        print(f"  {label} trained ({fitted_seconds[label]}s)",flush=True)
    if tf is not None and name=="yield_general":
        # Unknown validation crop labels are documented and excluded from
        # early stopping, consistent with the selection coverage.
        val_supported=np.array([c in scales for c in cv],dtype=bool)
        for label,model in neural_models(tf,xtr.shape[1]):
            start=time.perf_counter()
            print(f"  Training {label} (up to {epochs} epochs)...",flush=True)
            hist=model.fit(xtr,ztr,validation_data=(xv[val_supported],zv[val_supported]),
                epochs=epochs,batch_size=128,verbose=0,
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True)])
            history_plot(hist,label,reports)
            candidates[label]=("keras",model)
            fitted_seconds[label]=round(time.perf_counter()-start,2)
            print(f"  {label} trained ({len(hist.history['loss'])} epochs, {fitted_seconds[label]}s)",flush=True)

    # Selection uses validation only — never test metrics.
    validation={}
    for label,(kind,model) in candidates.items():
        validation[label]=regression_metrics(yv,supported_prediction(model,kind,xv,cv,scales),cv,scales)[0]
    winner=min(validation,key=lambda k: (validation[k]["macro_normalized_mae"],))
    print(f"  Selected by validation macro normalized MAE: {winner}",flush=True)

    # Only now use the untouched test split for final comparisons.
    xt,yt,rawt=load_split(source,"test")
    ct=crop_labels(rawt,name)
    test={}; rows=[]
    for label,(kind,model) in candidates.items():
        pred=supported_prediction(model,kind,xt,ct,scales)
        test[label],by_crop=regression_metrics(yt,pred,ct,scales)
        rows.append({"model":label,"selected":label==winner,"training_seconds":fitted_seconds[label],
                     **{f"validation_{k}":v for k,v in validation[label].items() if k!="unseen_crops"},
                     **{f"test_{k}":v for k,v in test[label].items() if k!="unseen_crops"}})
        if label==winner:
            pd.DataFrame(by_crop).to_csv(reports/"selected_test_metrics_by_crop.csv",index=False)
            pred_df=rawt.copy(); pred_df["predicted_yield"]=pred
            pred_df["supported_crop"]=np.array([c in scales for c in ct])
            pred_df.to_csv(reports/"selected_test_predictions.csv",index=False)
            mask=pred_df.supported_crop.to_numpy()
            actual=yt[mask]; predicted=pred[mask]
            fig, ax=plt.subplots(figsize=(7,6))
            ax.scatter(np.log1p(actual),np.log1p(predicted),alpha=.45,s=12,color="#21825a")
            limit=max(np.log1p(actual).max(),np.log1p(predicted).max())
            ax.plot([0,limit],[0,limit],"--",color="#a33")
            ax.set(title=f"{name}: actual vs predicted (test)",xlabel="log1p(actual yield)",ylabel="log1p(predicted yield)")
            save_plot(fig,reports/"actual_vs_predicted.png")
            fig,ax=plt.subplots(figsize=(8,4.5))
            ax.scatter(np.log1p(predicted),np.log1p(actual)-np.log1p(predicted),alpha=.4,s=12,color="#21825a")
            ax.axhline(0,linestyle="--",color="#a33")
            ax.set(title="Test residuals on log scale",xlabel="log1p(predicted yield)",ylabel="log1p(actual) − log1p(predicted)")
            save_plot(fig,reports/"residual_plot.png")
    pd.DataFrame(rows).to_csv(reports/"model_comparison.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,5))
    ranking=sorted(validation,key=lambda k:validation[k]["macro_normalized_mae"],reverse=True)
    ax.barh(ranking,[validation[k]["macro_normalized_mae"] for k in ranking],
            color=["#166534" if k==winner else "#a7cbb6" for k in ranking])
    ax.set(title="Validation comparison (lower is better)",xlabel="Macro normalized MAE")
    save_plot(fig,reports/"validation_comparison.png")
    kind,model=candidates[winner]
    return save_artifact(artifact,source,meta,model,kind,winner,test[winner],{
        "model_output": "raw_yield" if kind=="median" else "log1p_yield",
        "yield_unit":"source dataset units; crop-specific physical units not independently verified",
        "validation_metrics":validation[winner],
        "validation_selection_metric":"macro_normalized_mae",
        "target_scale_by_crop":scales,
        "trained_crops":sorted(scales),
        "validation_all_models":validation,"test_all_models":test,
        "neural_networks_included": bool(tf is not None and name=="yield_general"),
        "limits":"Raw pooled error metrics use source-scale values; not comparable physical units across crops. Model cannot guarantee farm-level yield."
    })


def train_recommendation(source, artifact, reports):
    reports.mkdir(parents=True,exist_ok=True)
    meta=json.loads((source/"metadata.json").read_text(encoding="utf-8"))
    xtr,ytr,_=load_split(source,"train"); xv,yv,_=load_split(source,"validation")
    models={}; validation={}; elapsed={}
    for label,model in classifiers().items():
        start=time.perf_counter()
        model.fit(xtr,ytr)
        validation[label]=classification_metrics(model,xv,yv)
        models[label]=model; elapsed[label]=round(time.perf_counter()-start,2)
        print(f"  {label} trained ({elapsed[label]}s), validation F1={validation[label]['f1_macro']:.4f}",flush=True)
    winner=max(validation,key=lambda k: (validation[k]["f1_macro"],validation[k]["top3_accuracy"]))
    print(f"  Selected by validation macro F1: {winner}",flush=True)
    xt,yt,rawt=load_split(source,"test")
    test={k:classification_metrics(v,xt,yt) for k,v in models.items()}
    rows=[{"model":k,"selected":k==winner,"training_seconds":elapsed[k],
           **{f"validation_{m}":v for m,v in validation[k].items()},
           **{f"test_{m}":v for m,v in test[k].items()}} for k in models]
    pd.DataFrame(rows).to_csv(reports/"model_comparison.csv",index=False)
    model=models[winner]; labels=model.classes_; pred=model.predict(xt)
    cm=confusion_matrix(yt,pred,labels=labels)
    pd.DataFrame(cm,index=labels,columns=labels).to_csv(reports/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(12,10))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Greens",xticklabels=labels,yticklabels=labels,ax=ax,cbar=False)
    ax.set(title=f"Test confusion matrix: {winner}",xlabel="Predicted crop",ylabel="Actual crop")
    save_plot(fig,reports/"confusion_matrix.png")
    rawt["predicted_crop"]=pred
    rawt.to_csv(reports/"selected_test_predictions.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ranking=sorted(validation,key=lambda k:validation[k]["f1_macro"])
    ax.barh(ranking,[validation[k]["f1_macro"] for k in ranking],color=["#166534" if k==winner else "#a7cbb6" for k in ranking])
    ax.set(xlim=(0,1.02),title="Validation macro F1 (higher is better)",xlabel="Macro F1")
    save_plot(fig,reports/"validation_comparison.png")

    # Source ranges per recommendation label, TRAINING ONLY; useful for explanation.
    rawtr=pd.read_csv(source/"train.csv")
    condition_ranges={}
    for c,part in rawtr.groupby("label"):
        condition_ranges[str(c)]={f:{"min":float(part[f].min()),"median":float(part[f].median()),"max":float(part[f].max())}
                                  for f in meta["source_features"]}
    return save_artifact(artifact,source,meta,model,"sklearn",winner,test[winner],{
        "model_output":"class_probabilities",
        "validation_selection_metric":"macro_f1",
        "validation_metrics":validation[winner],
        "classes":labels.tolist(),
        "training_conditions_by_crop":condition_ranges,
        "validation_all_models":validation,"test_all_models":test,
        "limits":"Classifier scores are uncalibrated model preferences, not probabilities of agricultural success. Nutrient source units need verification."
    })


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data"/"processed")
    parser.add_argument("--models-dir",type=Path,default=ROOT/"backend"/"models")
    parser.add_argument("--reports-dir",type=Path,default=ROOT/"reports"/"model_training")
    parser.add_argument("--epochs",type=int,default=60,help="Maximum epochs per neural network")
    parser.add_argument("--skip-neural",action="store_true",help="Classical models only (not the full project run)")
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("--epochs must be positive")
    for name in TASKS:
        if not (args.data_dir/name/"preprocessor.joblib").is_file():
            raise FileNotFoundError(f"Run 02_preprocess.py first; missing {name}")
    tf=None
    if not args.skip_neural:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow required for full training. Install the project requirements.") from exc
        tf.keras.utils.set_random_seed(SEED)
        try:
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass
    args.models_dir.mkdir(parents=True,exist_ok=True)
    args.reports_dir.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid")
    summary={"random_seed":SEED,"tensorflow_version":tf.__version__ if tf is not None else None,
             "full_neural_run": tf is not None, "models":{}}
    for name in TASKS:
        print(f"\n=== {name} ===",flush=True)
        if name=="recommendation":
            result=train_recommendation(args.data_dir/name,args.models_dir/name,args.reports_dir/name)
        else:
            result=train_yield(name,args.data_dir/name,args.models_dir/name,args.reports_dir/name,tf,args.epochs)
        summary["models"][name]=result
    for base in (args.models_dir,args.reports_dir):
        (base/"training_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\n=== FINAL TEST RESULTS — validation-selected models ===",flush=True)
    for name,result in summary["models"].items():
        m=result["test_metrics"]
        values=(f"R2={m['r2_raw']:.4f}, MAE={m['mae_raw']:.4f}, normalized MAE={m['macro_normalized_mae']:.4f}, "
                f"coverage={m['coverage']:.1%}" if name.startswith("yield") else
                f"Accuracy={m['accuracy']:.4f}, macro F1={m['f1_macro']:.4f}, top-3 accuracy={m['top3_accuracy']:.4f}")
        print(f"{name}: {result['selected_model']} | {values}",flush=True)
    print(f"Models saved to {args.models_dir.resolve()}")
    print(f"Reports saved to {args.reports_dir.resolve()}")
    if args.skip_neural:
        print("NOTE: neural networks were skipped; this is not the full experiment.")

if __name__=="__main__":
    main()
