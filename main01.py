"""
AAT Report: Predictive Fault Detection in Industrial Robotics.

This script creates a complete machine-learning analysis:
- Exploratory Data Analysis (EDA)
- Six algorithms: TabNet, Isolation Forest, HistGradientBoosting,
  Stacking Classifier, Random Forest, and QDA
- Training/testing accuracy, cross-validation scores, confusion matrix details,
  precision, recall, F1-score, and ROC-AUC

"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"
MPL_DIR = BASE_DIR / ".matplotlib"

os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))
warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.datasets import make_classification
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


RANDOM_STATE = 42
N_SAMPLES = 2000


def prepare_output_dirs() -> None:
    """Create output folders and refresh analysis artifacts only."""
    for folder in (FIGURES_DIR, REPORTS_DIR, MPL_DIR):
        folder.mkdir(exist_ok=True)

    generated_patterns = [
        "*.png",
        "*.csv",
    ]
    for pattern in generated_patterns:
        for path in FIGURES_DIR.glob(pattern):
            if path.is_file():
                path.unlink()


def figure_path(filename: str) -> Path:
    return FIGURES_DIR / filename


def save_current_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(figure_path(filename), dpi=180, bbox_inches="tight")
    plt.close()


def scaled_fault_scores(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores).reshape(-1, 1)
    return MinMaxScaler().fit_transform(values).ravel()


def make_robotics_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load and prepare the AI4I 2020 Predictive Maintenance dataset.

    Source: UCI Machine Learning Repository / AI4I 2020 Predictive
    Maintenance Dataset (Matzka, 2020). Real industrial sensor readings
    from a milling machine process, used here as a stand-in for the
    robotics sensor suite described in the report.
    """
    data_path = BASE_DIR / "data" / "ai4i2020.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Expected dataset at {data_path}. Download ai4i2020.csv from "
            "Kaggle/UCI and place it there."
        )

    raw = pd.read_csv(data_path)

    rename_map = {
        "Air temperature [K]": "Air_Temperature",
        "Process temperature [K]": "Process_Temperature",
        "Rotational speed [rpm]": "Rotational_Speed",
        "Torque [Nm]": "Torque_Applied",
        "Tool wear [min]": "Tool_Wear",
    }
    df = raw.rename(columns=rename_map)

    # One-hot encode product quality type (L/M/H) as a numeric feature
    df["Type_Medium"] = (df["Type"] == "M").astype(int)
    df["Type_High"] = (df["Type"] == "H").astype(int)

    feature_names = [
        "Air_Temperature",
        "Process_Temperature",
        "Rotational_Speed",
        "Torque_Applied",
        "Tool_Wear",
        "Type_Medium",
        "Type_High",
    ]

    df["Fault_Label"] = df["Machine failure"].astype(int)
    df = df[feature_names + ["Fault_Label"]].reset_index(drop=True)

    return df, feature_names


def create_eda_figures(df: pd.DataFrame, feature_names: list[str]) -> dict[str, object]:
    counts = df["Fault_Label"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Normal (0)", "Fault (1)"],
        counts.values,
        color=["#27835f", "#d14b57"],
        edgecolor="black",
    )
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            str(value),
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Class Distribution: Normal vs Fault", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Samples")
    ax.set_ylim(0, max(counts.values) * 1.16)
    save_current_figure("eda_class_distribution.png")

    fig, ax = plt.subplots(figsize=(11, 8))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        ax=ax,
        linewidths=0.4,
        annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    save_current_figure("eda_correlation_heatmap.png")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, column in zip(axes.flatten(), feature_names):
        ax.hist(
            df.loc[df["Fault_Label"] == 0, column],
            bins=30,
            alpha=0.62,
            color="#27835f",
            label="Normal",
            density=True,
        )
        ax.hist(
            df.loc[df["Fault_Label"] == 1, column],
            bins=30,
            alpha=0.62,
            color="#d14b57",
            label="Fault",
            density=True,
        )
        ax.set_title(column, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Feature Distributions by Class", fontsize=14, fontweight="bold")
    save_current_figure("eda_feature_distributions.png")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, column in zip(axes.flatten(), feature_names):
        df.boxplot(
            column=column,
            by="Fault_Label",
            ax=ax,
            patch_artist=True,
            boxprops={"facecolor": "#cfe8ef", "color": "#245c73"},
            medianprops={"color": "#9b1d35", "linewidth": 2},
        )
        ax.set_title(column, fontsize=9)
        ax.set_xlabel("Fault Label")
    fig.suptitle("Box Plots by Fault Label", fontsize=14, fontweight="bold")
    save_current_figure("eda_boxplots.png")

    summary = df[feature_names].describe().T
    summary["missing_values"] = df[feature_names].isna().sum()
    summary["normal_mean"] = df[df["Fault_Label"] == 0][feature_names].mean()
    summary["fault_mean"] = df[df["Fault_Label"] == 1][feature_names].mean()
    summary["mean_difference"] = summary["fault_mean"] - summary["normal_mean"]
    summary.to_csv(figure_path("eda_summary_statistics.csv"))

    return {"counts": counts, "summary": summary, "correlation": corr}


def get_models() -> dict[str, dict[str, object]]:
    hgb = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.07,
        l2_regularization=0.05,
        random_state=RANDOM_STATE,
    )
    random_forest = RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    qda = QuadraticDiscriminantAnalysis(reg_param=0.08)
    stacking = StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=160, random_state=RANDOM_STATE, n_jobs=-1)),
            ("extra", ExtraTreesClassifier(n_estimators=160, random_state=RANDOM_STATE, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=140, random_state=RANDOM_STATE)),
        ],
        final_estimator=GradientBoostingClassifier(random_state=RANDOM_STATE),
        cv=5,
        n_jobs=1,
    )
    tabnet = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.4,
        seed=RANDOM_STATE,
        verbose=0,
        device_name="cpu",
    )
    isolation = IsolationForest(
        n_estimators=250,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    return {
        "TabNet": {"model": tabnet, "scaled": True, "kind": "tabnet"},
        "Isolation Forest": {"model": isolation, "scaled": True, "kind": "anomaly"},
        "HistGradientBoosting": {"model": hgb, "scaled": False, "kind": "supervised"},
        "Stacking Classifier": {"model": stacking, "scaled": False, "kind": "supervised"},
        "Random Forest": {"model": random_forest, "scaled": False, "kind": "supervised"},
        "QDA": {"model": qda, "scaled": True, "kind": "supervised"},
    }


def evaluate_models(
    df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object], dict[str, object]]:
    x_data = df[feature_names].values.astype(np.float32)
    y_data = df["Fault_Label"].values.astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_data,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    models = get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: dict[str, dict[str, object]] = {}
    matrices: dict[str, np.ndarray] = {}
    roc_data: dict[str, np.ndarray] = {}

    for name, config in models.items():
        model = config["model"]
        use_scaled = bool(config["scaled"])
        kind = str(config["kind"])
        xtr = x_train_scaled if use_scaled else x_train
        xte = x_test_scaled if use_scaled else x_test

        if kind == "tabnet":
            model.fit(
                xtr,
                y_train,
                eval_set=[(xte, y_test)],
                eval_name=["test"],
                eval_metric=["accuracy"],
                max_epochs=35,
                patience=8,
                batch_size=256,
                virtual_batch_size=128,
                num_workers=0,
            )
            y_train_pred = model.predict(xtr)
            y_test_pred = model.predict(xte)
            y_score = model.predict_proba(xte)[:, 1]
            cv_mean = np.nan
            cv_std = np.nan
        elif kind == "anomaly":
            normal_train = xtr[y_train == 0]
            model.fit(normal_train)
            train_scores = -model.decision_function(xtr)
            test_scores = -model.decision_function(xte)
            threshold = np.quantile(train_scores[y_train == 0], 1 - y_train.mean())
            y_train_pred = (train_scores >= threshold).astype(int)
            y_test_pred = (test_scores >= threshold).astype(int)
            y_score = scaled_fault_scores(test_scores)
            cv_mean = np.nan
            cv_std = np.nan
        else:
            model.fit(xtr, y_train)
            y_train_pred = model.predict(xtr)
            y_test_pred = model.predict(xte)
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(xte)[:, 1]
            else:
                y_score = scaled_fault_scores(model.decision_function(xte))
            cv_scores = cross_val_score(model, xtr, y_train, cv=cv, scoring="accuracy", n_jobs=1)
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

        cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        test_accuracy = accuracy_score(y_test, y_test_pred)

        results[name] = {
            "Training Accuracy (%)": round(accuracy_score(y_train, y_train_pred) * 100, 2),
            "Testing Accuracy (%)": round(test_accuracy * 100, 2),
            "CV Accuracy Mean (%)": "N/A" if np.isnan(cv_mean) else round(cv_mean * 100, 2),
            "CV Accuracy Std (%)": "N/A" if np.isnan(cv_std) else round(cv_std * 100, 2),
            "Precision (%)": round(precision_score(y_test, y_test_pred, zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(y_test, y_test_pred, zero_division=0) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, y_test_pred, zero_division=0) * 100, 2),
            "ROC-AUC (%)": round(roc_auc_score(y_test, y_score) * 100, 2),
            "True Positive (TP)": int(tp),
            "True Negative (TN)": int(tn),
            "False Positive (FP)": int(fp),
            "False Negative (FN)": int(fn),
        }
        matrices[name] = cm
        roc_data[name] = y_score

    results_df = pd.DataFrame(results).T
    for column in ["True Positive (TP)", "True Negative (TN)", "False Positive (FP)", "False Negative (FN)"]:
        results_df[column] = results_df[column].astype(int)
    results_df.to_csv(figure_path("analysis_table_results.csv"))
    pd.DataFrame({"Actual": y_test}).to_csv(figure_path("test_labels.csv"), index=False)

    split_info = {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "x_train_scaled": x_train_scaled,
        "x_test_scaled": x_test_scaled,
    }
    return results_df, matrices, roc_data, models, split_info


def create_model_figures(
    results_df: pd.DataFrame,
    matrices: dict[str, np.ndarray],
    roc_data: dict[str, np.ndarray],
    models: dict[str, dict[str, object]],
    split_info: dict[str, object],
    feature_names: list[str],
) -> None:
    y_test = split_info["y_test"]
    model_names = list(results_df.index)
    palette = ["#2b6cb0", "#c05621", "#2f855a", "#805ad5", "#b83280", "#4a5568"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, cm) in zip(axes.flatten(), matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Normal", "Fault"],
            yticklabels=["Normal", "Fault"],
            linewidths=1,
            cbar=False,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices for All Six Algorithms", fontsize=14, fontweight="bold")
    save_current_figure("confusion_matrices_all_algorithms.png")

    for name, cm in matrices.items():
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Normal", "Fault"],
            yticklabels=["Normal", "Fault"],
            linewidths=1,
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(f"{name} Confusion Matrix", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        safe_name = name.lower().replace(" ", "_").replace("-", "_")
        save_current_figure(f"cm_{safe_name}.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for (name, scores), color in zip(roc_data.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = float(results_df.loc[name, "ROC-AUC (%)"]) / 100
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for Fault Detection Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    save_current_figure("roc_curves_all_algorithms.png")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(model_names))
    width = 0.36
    train_acc = results_df["Training Accuracy (%)"].astype(float).values
    test_acc = results_df["Testing Accuracy (%)"].astype(float).values
    bars1 = ax.bar(x - width / 2, train_acc, width, label="Training", color="#2b6cb0", edgecolor="black")
    bars2 = ax.bar(x + width / 2, test_acc, width, label="Testing", color="#c05621", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=18, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(40, 105)
    ax.set_title("Training and Testing Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.45,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_current_figure("accuracy_comparison.png")

    rf_model = models["Random Forest"]["model"]
    importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(importances.index, importances.values, color="#2f855a", edgecolor="black")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance from Random Forest", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for bar, value in zip(bars, importances.values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=8)
    save_current_figure("feature_importance_random_forest.png")

    metrics = ["Testing Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)", "ROC-AUC (%)"]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    for (name, row), color in zip(results_df.iterrows(), palette):
        values = [float(row[metric]) for metric in metrics]
        values += values[:1]
        ax.plot(angles, values, color=color, linewidth=2, label=name)
        ax.fill(angles, values, color=color, alpha=0.07)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "AUC"], fontsize=10)
    ax.set_ylim(40, 105)
    ax.set_title("Multi-Metric Model Comparison", fontsize=14, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.34, 1.1), fontsize=8)
    save_current_figure("radar_chart.png")


def main() -> None:
    prepare_output_dirs()
    np.random.seed(RANDOM_STATE)
    sns.set_theme(style="whitegrid")

    df, feature_names = make_robotics_dataset()
    df.to_csv(figure_path("simulated_robotics_fault_dataset.csv"), index=False)

    eda = create_eda_figures(df, feature_names)
    results_df, matrices, roc_data, models, split_info = evaluate_models(df, feature_names)
    create_model_figures(results_df, matrices, roc_data, models, split_info, feature_names)

    metric_columns = [
        "Training Accuracy (%)",
        "Testing Accuracy (%)",
        "CV Accuracy Mean (%)",
        "CV Accuracy Std (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
        "ROC-AUC (%)",
    ]
    cm_columns = ["True Positive (TP)", "True Negative (TN)", "False Positive (FP)", "False Negative (FN)"]

    print("\n" + "=" * 110)
    print("ANALYSIS TABLE - ROBOTICS FAULT DETECTION")
    print("=" * 110)
    print(results_df[metric_columns].to_string())
    print("\nCONFUSION MATRIX DETAILS")
    print(results_df[cm_columns].to_string())
    print(f"\nFigures and CSV files saved to: {FIGURES_DIR}")
    print(f"Independent reports are kept in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
