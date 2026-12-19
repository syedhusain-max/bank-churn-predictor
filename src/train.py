"""Train and compare three churn models on the bank customer dataset (Churn_Modelling.csv).

Models compared on the same held-out test set:
  1. Logistic regression  (simple baseline)
  2. XGBoost              (gradient-boosted trees, served in the app)
  3. Keras neural network (small MLP, deep-learning comparison)

Writes:
  models/xgb_model.json, models/model_info.json   -> used by the Streamlit app
  outputs/*.png, outputs/metrics.json, RESULTS.md  -> charts and numbers for the README
  data/sample_customers.csv                        -> example file for the app's batch tab

Example:
    python src/train.py --data data/Churn_Modelling.csv
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    FEATURES,
    FRIENDLY,
    GEOGRAPHIES,
    LABEL,
    REQUIRED_COLUMNS,
    to_features,
)


def best_f1_threshold(y_true, prob):
    """Pick the decision threshold that maximises F1 on the validation set."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def scores(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def capture_rate(y_true, prob, top_frac):
    """Share of all churners found if the bank contacts only the riskiest top_frac of customers."""
    n = max(1, int(len(prob) * top_frac))
    top = np.argsort(prob)[::-1][:n]
    return float(np.asarray(y_true)[top].sum() / max(1, np.sum(y_true)))


def train_mlp(X_tr, y_tr, X_va, y_va, seed):
    import keras
    import tensorflow as tf
    from keras import layers

    tf.random.set_seed(seed)
    scaler = StandardScaler().fit(X_tr)
    pos = y_tr.mean()
    class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos}
    model = keras.Sequential(
        [
            keras.Input(shape=(X_tr.shape[1],)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    stop = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=10, restore_best_weights=True
    )
    model.fit(
        scaler.transform(X_tr),
        y_tr,
        validation_data=(scaler.transform(X_va), y_va),
        epochs=150,
        batch_size=64,
        class_weight=class_weight,
        callbacks=[stop],
        verbose=0,
    )
    return lambda X: model.predict(scaler.transform(np.asarray(X)), verbose=0).ravel()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True, help="Path to Churn_Modelling.csv")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--sample-path", default="data/sample_customers.csv")
    ap.add_argument(
        "--skip-mlp",
        action="store_true",
        help="Skip the Keras model (no TensorFlow needed)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    models_dir, out_dir = Path(args.models_dir), Path(args.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    if LABEL not in df.columns:
        raise SystemExit(f"Column '{LABEL}' not found. Is this Churn_Modelling.csv?")
    X = to_features(df)
    y = df[LABEL].astype(int).to_numpy()
    print(f"{len(df):,} customers | churn rate {y.mean():.1%}")

    # 70% train / 15% validation / 15% test, keeping the churn rate equal in each.
    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=args.seed
    )
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=args.seed
    )
    X_tr, X_va, X_te = X.iloc[idx_tr], X.iloc[idx_va], X.iloc[idx_te]
    y_tr, y_va, y_te = y[idx_tr], y[idx_va], y[idx_te]

    predictors = {}

    # 1. Logistic regression baseline
    logreg = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
    )
    logreg.fit(X_tr, y_tr)
    predictors["Logistic regression"] = lambda Z: logreg.predict_proba(Z)[:, 1]

    # 2. XGBoost
    clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=(1 - y_tr.mean()) / y_tr.mean(),
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=args.seed,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    booster = clf.get_booster()[: clf.best_iteration + 1]  # keep only the best trees
    predictors["XGBoost"] = lambda Z: booster.predict(xgb.DMatrix(Z))
    assert np.allclose(
        predictors["XGBoost"](X_te), clf.predict_proba(X_te)[:, 1], atol=1e-5
    )

    # 3. Keras neural network
    if not args.skip_mlp:
        predictors["Neural network (Keras)"] = train_mlp(
            X_tr.to_numpy(), y_tr, X_va.to_numpy(), y_va, args.seed
        )

    # Evaluate: threshold chosen on validation, scores reported on test.
    results, test_probs = {}, {}
    for name, predict in predictors.items():
        threshold = best_f1_threshold(y_va, predict(X_va))
        test_probs[name] = predict(X_te)
        results[name] = scores(y_te, test_probs[name], threshold)
        print(
            f"{name:24s} ROC-AUC {results[name]['roc_auc']:.3f} | PR-AUC {results[name]['pr_auc']:.3f} "
            f"| F1 {results[name]['f1']:.3f}"
        )

    xgb_res = results["XGBoost"]
    xgb_prob = test_probs["XGBoost"]
    capture10, capture20 = (
        capture_rate(y_te, xgb_prob, 0.10),
        capture_rate(y_te, xgb_prob, 0.20),
    )

    # Save what the app needs.
    booster.save_model(str(models_dir / "xgb_model.json"))
    info = {
        "features": FEATURES,
        "threshold": xgb_res["threshold"],
        "base_churn_rate": float(y_tr.mean()),
        "xgboost_version": xgb.__version__,
        "test_metrics": xgb_res,
        "capture_top10": capture10,
        "capture_top20": capture20,
    }
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2))

    # Example file for the app's batch tab (no labels, no names).
    sample_path = Path(args.sample_path)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ["CustomerId"] + REQUIRED_COLUMNS if c in df.columns]
    df.iloc[idx_te[:50]][keep].to_csv(sample_path, index=False)

    # ---- charts
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, prob in test_probs.items():
        fpr, tpr, _ = roc_curve(y_te, prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
        p, r, _ = precision_recall_curve(y_te, prob)
        axes[1].plot(r, p, label=f"{name} (AP {results[name]['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(
        title="ROC curve (test set)",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axes[1].axhline(y_te.mean(), color="k", ls="--", lw=0.8)
    axes[1].set(
        title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision"
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_te,
        (xgb_prob >= xgb_res["threshold"]).astype(int),
        display_labels=["Stays", "Leaves"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("XGBoost confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    contribs = booster.predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]
    chart_names = {**FRIENDLY, "Gender_Male": "Gender (male)"}
    chart_names.update({f"Geography_{g}": f"Country: {g}" for g in GEOGRAPHIES})
    try:
        import shap

        shap.summary_plot(
            contribs, X_te.rename(columns=chart_names), show=False, plot_size=(8, 5)
        )
        plt.title("What drives churn: SHAP values (test set)")
    except ImportError:
        order = np.argsort(np.abs(contribs).mean(0))
        plt.figure(figsize=(8, 5))
        plt.barh(
            [FRIENDLY.get(FEATURES[i], FEATURES[i]) for i in order],
            np.abs(contribs).mean(0)[order],
        )
        plt.title("Mean |SHAP value| (test set)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=130)
    plt.close("all")

    # ---- numbers
    metrics = {
        "models": results,
        "capture_top10": capture10,
        "capture_top20": capture20,
        "n_train": len(idx_tr),
        "n_val": len(idx_va),
        "n_test": len(idx_te),
        "churn_rate": float(y.mean()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    best = max(results, key=lambda n: results[n]["pr_auc"])
    lines = [
        "| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['roc_auc']:.3f} | {r['pr_auc']:.3f} | {r['precision']:.2%} "
            f"| {r['recall']:.2%} | {r['f1']:.3f} |"
        )
    lines += [
        "",
        f"Best model by PR-AUC: **{best}**. Test set: {len(idx_te):,} customers, churn rate {y_te.mean():.1%}.",
        (
            f"Business view (XGBoost): contacting the riskiest **10%** of customers reaches "
            f"**{capture10:.0%}** of all churners; the riskiest **20%** reaches **{capture20:.0%}**."
        ),
    ]
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
