"""PGA Tour top-10 prediction — reproducible pipeline.

The goal is to estimate, before a tournament starts, how likely a player is to
finish inside the top 10.  Features are built only from information that was
available *before* the event (prior-event form, prior course history, field
strength proxies), so the evaluation is honest.

Usage
-----
    python -m src.pga_top10 --data data/PgaTourData.csv

    # quick smoke test on a small sample
    python -m src.pga_top10 --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42

#: Shortlist size used for the business-facing "top-k hit rate" metric.
K = 10

#: Features are deliberately restricted to information known before the event.
#: ``hole_par`` is excluded: in this dataset it equals par x rounds played, so it
#: leaks whether a player made the cut (see README, "Leakage audit").
FEATURES = [
    "prev_sg_putt",
    "prev_sg_arg",
    "prev_sg_app",
    "prev_sg_ott",
    "prev_sg_t2g",
    "course_sg_t2g",
    "course_experience",
    "course_scoring",
    "player_top10_rate",
    "purse",
    "is_no_cut",
]

SG_COLUMNS = ["sg_putt", "sg_arg", "sg_app", "sg_ott", "sg_t2g"]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw tournament-level CSV and define the target."""
    df = pd.read_csv(path)
    df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], errors="ignore")
    df["date"] = pd.to_datetime(df["date"])

    # Target: a top-10 finish requires making the cut. ``pos`` is missing for
    # players who missed the cut, hence the explicit made_cut condition.
    df["top10"] = ((df["made_cut"] == 1) & (df["pos"] <= 10)).astype(int)

    # Rolling features must respect chronology within each player.
    df = df.sort_values(["player id", "date"], kind="mergesort").reset_index(drop=True)
    return df


def _prior_mean(series: pd.Series, window: int) -> pd.Series:
    """Mean of the previous ``window`` observations (never the current row)."""
    return series.shift(1).rolling(window, min_periods=1).mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged, player-relative and course-relative features.

    All rolling windows are computed *within* a player (and within a
    player-course pair for the affinity features) so that values never bleed
    across players at group boundaries.
    """
    out = df.copy()

    # Total strokes are not comparable between 2-round and 4-round events.
    out["scoring_per_round"] = out["strokes"] / out["n_rounds"]

    # Recent form: mean strokes-gained over the player's previous 5 events.
    for col in SG_COLUMNS:
        out[f"prev_{col}"] = out.groupby("player id")[col].transform(
            lambda s: _prior_mean(s, 5)
        )

    # Course affinity: how the player has historically performed at this course.
    at_course = out.groupby(["player id", "course"], sort=False)
    out["course_sg_t2g"] = at_course["sg_t2g"].transform(
        lambda s: _prior_mean(s, 10)
    )
    out["course_scoring"] = at_course["scoring_per_round"].transform(
        lambda s: _prior_mean(s, 10)
    ) - 72.0
    out["course_experience"] = at_course.cumcount()

    # First visit to a course: fall back to the player's own prior form
    # (still strictly backwards-looking), then drop players with no history.
    player_prior_scoring = out.groupby("player id")["scoring_per_round"].transform(
        lambda s: _prior_mean(s, 10_000)
    ) - 72.0
    out["course_sg_t2g"] = out["course_sg_t2g"].fillna(out["prev_sg_t2g"])
    out["course_scoring"] = out["course_scoring"].fillna(player_prior_scoring)
    out["course_experience"] = out["course_experience"].fillna(0)

    out["is_no_cut"] = out["no_cut"].astype(int)

    # Point-in-time hit rate: share of the player's previous 20 events that
    # ended in a top-10 finish. Uses past outcomes only, so it cannot leak.
    out["player_top10_rate"] = out.groupby("player id")["top10"].transform(
        lambda s: _prior_mean(s, 20)
    ).fillna(df["top10"].mean())

    out = out.dropna(subset=["prev_sg_t2g", "course_scoring", "is_no_cut"])
    return out


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
def make_models(y_train: pd.Series) -> tuple[dict, dict]:
    """Return {name: estimator} and {name: hyper-parameter grid}."""
    scale_pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=SEED, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=SEED,
            class_weight="balanced_subsample",
            n_jobs=1,  # GridSearchCV parallelises across fits
        ),
        "XGBoost": XGBClassifier(
            random_state=SEED,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
        ),
    }

    grids = {
        "Logistic Regression": {"classifier__C": [0.1, 1.0, 10.0]},
        "Random Forest": {"classifier__n_estimators": [200]},
        "XGBoost": {
            "classifier__n_estimators": [200, 400],
            "classifier__learning_rate": [0.05, 0.1],
        },
    }
    return models, grids


def build_pipeline(model, use_smote: bool = True) -> ImbPipeline:
    """Preprocess -> optional SMOTE -> classifier.

    SMOTE is inside the pipeline, so it is fitted on training folds only and
    never touches the validation or test data.
    """
    steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("classifier", model))
    return ImbPipeline(steps)


def split_data(df: pd.DataFrame, mode: str = "temporal"):
    """Split into train/test.

    ``temporal`` trains on every season before 2022 and tests on 2022, which is
    the realistic use case: predict an upcoming season from the past.
    ``random`` reproduces a stratified random split for comparison.
    """
    X, y = df[FEATURES], df["top10"]
    if mode == "temporal":
        test_season = int(df["season"].max())
        train_mask = df["season"] < test_season
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[~train_mask], y[~train_mask]
        meta = df.loc[~train_mask, ["season", "tournament id", "player", "top10"]]
    elif mode == "random":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )
        meta = df.loc[X_test.index, ["season", "tournament id", "player", "top10"]]
    else:
        raise ValueError(f"unknown split mode: {mode}")
    return X_train, y_train, X_test, y_test, meta


def top_k_hit_rate(meta: pd.DataFrame, prob: np.ndarray, k: int = 10) -> dict:
    """Of the k highest-ranked players per event, what share finished top 10?

    This mirrors how a prediction is actually used (a shortlist per event)
    and is easier to communicate than a threshold-based F1 score.
    """
    frame = meta[["tournament id", "top10"]].copy()
    frame["prob"] = prob
    hit_rates, base_rates = [], []
    for _, group in frame.groupby("tournament id"):
        if len(group) < k * 2:
            continue
        picks = group.nlargest(k, "prob")
        hit_rates.append(picks["top10"].mean())
        base_rates.append(group["top10"].mean())
    if not hit_rates:
        return {"k": k, "hit_rate": float("nan"), "base_rate": float("nan"), "lift": float("nan")}
    hit, base = float(np.mean(hit_rates)), float(np.mean(base_rates))
    return {"k": k, "hit_rate": hit, "base_rate": base, "lift": hit / base if base else float("nan")}


def evaluate(name: str, model, X_test, y_test, meta) -> dict:
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "avg_precision": average_precision_score(y_test, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    result.update(
        {f"top_{key}": value for key, value in top_k_hit_rate(meta, prob, K).items() if key != "k"}
    )
    return result


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style():
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "axes.titleweight": "bold"})


def save_figure(fig, out_dir: Path, name: str):
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_class_balance(df, out_dir):
    counts = df["top10"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(["Outside top 10", "Top 10"], counts.values, color=["#8da0cb", "#e78ac3"])
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_ylabel("Player-events")
    ax.set_title(f"Class balance: {counts[1] / counts.sum():.1%} of rows are top-10 finishes")
    ax.set_ylim(0, counts.max() * 1.12)
    return save_figure(fig, out_dir, "class-balance")


def plot_correlation(df, out_dir):
    corr = df[FEATURES + ["top10"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation between engineered features and the target")
    return save_figure(fig, out_dir, "correlation-heatmap")


def plot_roc_curves(models, X_test, y_test, out_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, prob):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.500)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves — 2022 holdout")
    ax.legend(loc="lower right", fontsize=8)
    return save_figure(fig, out_dir, "roc-curves")


def plot_pr_curves(models, X_test, y_test, out_dir):
    baseline = y_test.mean()
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        ax.plot(rec, prec, label=f"{name} (AP = {ap:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1, label=f"Base rate = {baseline:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves — 2022 holdout")
    ax.legend(loc="upper right", fontsize=8)
    return save_figure(fig, out_dir, "precision-recall-curves")


def plot_confusion_matrices(models, X_test, y_test, out_dir):
    paths = []
    for name, model in models.items():
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(X_test), ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(name, fontsize=10)
        paths.append(save_figure(fig, out_dir, f"confusion-{name.split()[0].lower()}"))
    return paths


def plot_feature_importance(model, out_dir):
    coefs = pd.Series(np.abs(model.named_steps["classifier"].coef_[0]), index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coefs.index, coefs.values, color="#4c72b0")
    ax.set_xlabel("Absolute standardised coefficient")
    ax.set_title("What drives a top-10 finish? (logistic regression)")
    return save_figure(fig, out_dir, "feature-importance")


def plot_model_comparison(results_df, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_df = results_df.set_index("model")[["roc_auc", "avg_precision", "f1"]]
    plot_df.plot(kind="bar", ax=ax, color=["#4c72b0", "#dd8452", "#55a868"], width=0.78)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the 2022 holdout")
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="x", rotation=15)
    return save_figure(fig, out_dir, "model-comparison")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def get_data_path(cli_value: str | None, smoke: bool) -> Path:
    candidates = [cli_value, os.environ.get("PGA_DATA_PATH"), "data/PgaTourData.csv"]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise FileNotFoundError(
        "Dataset not found. Download 'ASA All PGA Raw Data - Tourn Level.csv' from "
        "https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022 "
        "and save it as data/PgaTourData.csv (or pass --data)."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="path to PgaTourData.csv")
    parser.add_argument("--split", default="temporal", choices=["temporal", "random"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--smoke", action="store_true", help="small sample, no grid search")
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args(argv)

    random.seed(SEED)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=FutureWarning)

    out_dir, fig_dir = Path(args.out), Path(args.figures)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _style()

    df = load_data(get_data_path(args.data, args.smoke))
    df = build_features(df)
    if args.smoke:
        df = df.sample(min(6000, len(df)), random_state=SEED).sort_values(["player id", "date"])
    print(
        f"rows={len(df):,} | top10 rate={df['top10'].mean():.3%} | "
        f"seasons={df['season'].min()}-{df['season'].max()}",
        flush=True,
    )

    X_train, y_train, X_test, y_test, meta = split_data(df, args.split)
    print(
        f"train={len(y_train):,} ({y_train.mean():.1%} positive) | "
        f"test={len(y_test):,} ({y_test.mean():.1%} positive)",
        flush=True,
    )

    models, grids = make_models(y_train)
    use_smote = not args.no_smote

    results, fitted = [], {}
    for name, estimator in models.items():
        pipeline = build_pipeline(estimator, use_smote=use_smote)
        grid = grids[name] if not args.smoke else {}
        search = GridSearchCV(
            pipeline, grid, cv=3, scoring="average_precision", n_jobs=-1, refit=True
        )
        started = time.perf_counter()
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        print(
            f"{name}: best={search.best_params_} | cv AP={search.best_score_:.3f} "
            f"| {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        results.append(evaluate(name, search.best_estimator_, X_test, y_test, meta))

    # Naive baselines put the model scores in context.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_prob = dummy.predict_proba(X_test)[:, 1]
    results.append({
        "model": "Baseline (majority class)",
        "accuracy": accuracy_score(y_test, dummy.predict(X_test)),
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "roc_auc": roc_auc_score(y_test, dummy_prob),
        "avg_precision": average_precision_score(y_test, dummy_prob),
        "tn": int((y_test == 0).sum()), "fp": 0, "fn": int((y_test == 1).sum()), "tp": 0,
        "top_hit_rate": np.nan, "top_base_rate": np.nan, "top_lift": np.nan,
    })

    results_df = pd.DataFrame(results).sort_values("avg_precision", ascending=False)
    results_df.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["model"]
    best_model = fitted.get(best_name)
    print("\n" + results_df.round(3).to_string(index=False), flush=True)

    if best_model is not None:
        prob = best_model.predict_proba(X_test)[:, 1]
        predictions = meta.copy()
        predictions["top10_probability"] = prob
        predictions.sort_values("top10_probability", ascending=False).to_csv(
            out_dir / "test_predictions.csv", index=False
        )
        summary = {
            "split": args.split,
            "rows": int(len(df)),
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "test_season": int(df["season"].max()) if args.split == "temporal" else None,
            "features": FEATURES,
            "best_model": best_name,
            "best_params": {k: str(v) for k, v in best_model.named_steps["classifier"].get_params().items()
                            if k in ("C", "n_estimators", "learning_rate", "min_samples_leaf")},
            "results": results_df.replace({np.nan: None}).to_dict(orient="records"),
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.smoke:
            print("\nSmoke run complete — figures skipped.")
            return 0

        plot_class_balance(df, fig_dir)
        plot_correlation(df, fig_dir)
        plot_roc_curves(fitted, X_test, y_test, fig_dir)
        plot_pr_curves(fitted, X_test, y_test, fig_dir)
        plot_confusion_matrices(fitted, X_test, y_test, fig_dir)
        plot_model_comparison(results_df, fig_dir)
        if "Logistic Regression" in fitted:
            plot_feature_importance(fitted["Logistic Regression"], fig_dir)
        print(f"Figures written to {fig_dir.resolve()}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
