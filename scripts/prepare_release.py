"""Generate a reproducible install list and actual model results; check staged files."""
from __future__ import annotations
import argparse
import json
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("yield_general", "yield_coconut", "recommendation")
TASK_LABELS = {"yield_general": "General crop yield", "yield_coconut": "Coconut yield", "recommendation": "Crop recommendation"}
REQUIRED = [
    "backend/app/main.py", "backend/app/routes/api.py", "backend/app/services/inference.py",
    "backend/tests/test_api.py", "frontend/package.json", "frontend/package-lock.json",
    "frontend/src/pages/Dashboard.jsx", "frontend/src/pages/Yield.jsx",
    "frontend/src/pages/Recommendation.jsx", "frontend/src/pages/Analytics.jsx",
    "frontend/IMAGE_CREDITS.md", "machine_learning/01_eda.py", "machine_learning/02_preprocess.py",
    "machine_learning/03_train_models.py", "README.md", ".gitignore",
]
PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "matplotlib", "seaborn", "fastapi", "pydantic", "uvicorn", "python-dotenv", "httpx"]

def get_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        raise RuntimeError(f"{name} is not installed in this Python environment. Activate the project .venv and install missing dependencies.") from None

def check_sources():
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError("Missing source files: " + ", ".join(missing))
    if 'chat_router' in (ROOT / "backend/app/main.py").read_text(encoding="utf-8") or 'pages/AgriBot' in (ROOT / "frontend/src/main.jsx").read_text(encoding="utf-8"):
        raise RuntimeError("AgriBot appears to be installed. This release is the core application without AgriBot; restore the Phase 6 and Phase 7 source files first.")

def package_list():
    try:
        tf = "tensorflow"
        tf_version = version(tf)
    except PackageNotFoundError:
        tf = "tensorflow-cpu"
        tf_version = get_version(tf)
    deps = [(name, get_version(name)) for name in PACKAGES] + [(tf, tf_version)]
    lines = ["# Captured direct dependencies from the working SmartAgri Python environment.",
             f"# Python {sys.version.split()[0]}; rebuild the model artifacts after installing.",
             "# This is a direct-dependency version list, not a complete transitive lockfile."]
    return "\n".join(lines + [f"{name}=={v}" for name,v in sorted(deps)]) + "\n"

def model_report():
    rows = []
    corpus = []
    for task in TASKS:
        path = ROOT / "backend" / "models" / task / "metadata.json"
        if not path.is_file():
            raise RuntimeError(f"Missing trained model metadata: {path.relative_to(ROOT)}. Run training first.")
        m = json.loads(path.read_text(encoding="utf-8"))
        if not (path.parent / m["model_file"]).is_file() or not (path.parent / m["preprocessor_file"]).is_file():
            raise RuntimeError(f"Missing saved artifact in backend/models/{task}.")
        test = m["test_metrics"]
        split = m["split_counts"]
        summary = (f"Accuracy {test['accuracy']:.2%}; macro F1 {test['f1_macro']:.4f}; top-3 accuracy {test['top3_accuracy']:.2%}"
                   if task == "recommendation" else
                   f"R² {test['r2_raw']:.4f}; MAE {test['mae_raw']:.4f}; normalized MAE {test['macro_normalized_mae']:.4f}; coverage {test['coverage']:.2%}")
        rows.append(f"| {TASK_LABELS[task]} | {m['selected_model']} | {split['train']:,} / {split['validation']:,} / {split['test']:,} | {test['evaluated_rows']:,} | {summary} |")
        corpus.append(f"### {TASK_LABELS[task]}\n\n- Selection metric: `{m['validation_selection_metric']}`\n- {m['limits']}\n")
    return "\n".join([
        "# Actual model evaluation",
        "",
        "Generated from the current local saved model metadata. Candidate selection uses validation scores; these are measured held-out test results, not targets or paper-reported scores.",
        "",
        "| Task | Selected model | Train / validation / test | Evaluated test rows | Test metrics |",
        "|---|---|---:|---:|---|",
        *rows,
        "",
        "Regression MAE is in recorded source units; the general and coconut yield scales are not directly comparable. R² is a coefficient of determination, not accuracy.",
        "",
        "Recommendation metrics measure the held-out classifier dataset only. A perfect dataset score is not a promise of field suitability.",
        "",
        "## Selection and limits",
        "",
        *corpus,
    ]) + "\n"

def forbidden(path):
    p = path.replace("\\", "/").casefold()
    parts = p.split("/")
    name = parts[-1]
    if name == ".env.example":
        return False
    if name in (".env","credentials.json","secrets.json") or name.startswith(".env."):
        return True
    if any(part in (".venv","venv","node_modules","dist","__pycache__", ".pytest_cache") for part in parts):
        return True
    if any(p.startswith(prefix) for prefix in ("data/raw/","data/processed/","backend/models/","reports/")) and name != ".gitkeep":
        return True
    if name.endswith((".csv",".joblib",".keras",".pkl",".pickle",".npy",".npz",".h5",".hdf5",".parquet",".pem",".key",".pfx",".p12",".zip",".7z",".tar.gz")):
        return True
    return False

def staged_check():
    result = subprocess.run(["git","-C",str(ROOT),"ls-files","-z"],capture_output=True,check=True)
    paths = [p for p in result.stdout.decode("utf-8","replace").split("\0") if p]
    if not paths:
        raise RuntimeError("No files staged. Run git add . first.")
    bad = [p for p in paths if forbidden(p)]
    if bad:
        raise RuntimeError("Refusing release: these tracked/staged paths need review and removal from Git's index (do not delete your local data):\n" + "\n".join(bad))
    required = set(REQUIRED + ["docs/model-results.md","requirements-reproducible.txt"])
    missing = required - set(paths)
    if missing:
        raise RuntimeError("Required release files are not staged: " + ", ".join(sorted(missing)))
    print(f"Release path check PASS: {len(paths)} files. Review git diff --cached for credentials and personal information before committing.")
    print("This is a path-based check, not a complete secret scanner.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-staged", action="store_true", help="Review the Git index without rewriting files.")
    args = parser.parse_args()
    try:
        check_sources()
        if args.check_staged:
            staged_check()
        else:
            deps, report = package_list(), model_report()
            (ROOT / "requirements-reproducible.txt").write_text(deps,encoding="utf-8")
            (ROOT / "docs" / "model-results.md").write_text(report,encoding="utf-8")
            print("Created requirements-reproducible.txt and docs/model-results.md from your local environment and actual models.")
            print("Next: run API tests, build the frontend, then stage and review your files.")
    except (RuntimeError, OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Release preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
