
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_FILE = PROJECT_ROOT / "results" / "amp_descriptors.csv"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

print("========== RANDOM FOREST CLASSIFICATION ==========")
print(f"Number of peptides: {len(df)}")


# ==========================================
# PREPARE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["peptide", "AMP"])
y = df["AMP"]

print(f"Number of original descriptors: {X.shape[1]}")


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# ==========================================
# RANDOM FOREST MODEL
# ==========================================

def create_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1-score": f1_score(y_test, predictions)
    }

    print(f"\n========== {model_name} RESULTS ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["AMP = 0", "AMP = 1"]
        )
    )

    return metrics, predictions


# ==========================================
# 1. RANDOM FOREST - ORIGINAL DESCRIPTORS
# ==========================================

print("\n========== ORIGINAL DESCRIPTORS ==========")

original_model = create_random_forest()

original_model.fit(X_train, y_train)

original_metrics, original_predictions = evaluate_model(
    original_model,
    X_test,
    y_test,
    "RANDOM FOREST - ORIGINAL DESCRIPTORS"
)


# ==========================================
# 2. RANDOM FOREST - PCA DESCRIPTORS
# ==========================================

print("\n========== PCA DESCRIPTORS ==========")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=0.95, svd_solver="full")

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"Original descriptors: {X_train.shape[1]}")
print(f"PCA components: {pca.n_components_}")

print(
    f"Explained variance: "
    f"{sum(pca.explained_variance_ratio_) * 100:.2f}%"
)

pca_model = create_random_forest()

pca_model.fit(X_train_pca, y_train)

pca_metrics, pca_predictions = evaluate_model(
    pca_model,
    X_test_pca,
    y_test,
    "RANDOM FOREST - PCA DESCRIPTORS"
)


# ==========================================
# 3. CONFUSION MATRIX PLOTS
# ==========================================

print("\n========== CONFUSION MATRIX PLOTS ==========")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

models = [
    (original_predictions, "Original Descriptors"),
    (pca_predictions, "PCA Descriptors")
]

for ax, (predictions, title) in zip(axes, models):

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["AMP = 0", "AMP = 1"]
    )

    display.plot(
        ax=ax,
        cmap="Purples",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(title, fontsize=13, fontweight="bold")

plt.suptitle(
    "Random Forest - Confusion Matrices",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

confusion_path = PLOTS_DIR / "random_forest_confusion_matrices.png"

plt.savefig(confusion_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print(f"Confusion matrices saved to: {confusion_path}")


# ==========================================
# 4. METRICS COMPARISON PLOT
# ==========================================

print("\n========== METRICS COMPARISON ==========")

metrics_df = pd.DataFrame(
    {
        "Original Descriptors": original_metrics,
        "PCA Descriptors": pca_metrics
    }
)

print("\nMetrics comparison:")
print(metrics_df.round(4))

fig, ax = plt.subplots(figsize=(10, 6))

metrics_df.plot(
    kind="bar",
    ax=ax,
    color=["#8174A8", "#C65F70"],
    width=0.7
)

ax.set_title(
    "Random Forest - Model Performance Comparison",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Evaluation Metrics", fontsize=11)
ax.set_ylabel("Score", fontsize=11)

ax.set_ylim(0, 1)
ax.set_xticklabels(metrics_df.index, rotation=0)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=False)

plt.tight_layout()

metrics_path = PLOTS_DIR / "random_forest_metrics_comparison.png"

plt.savefig(metrics_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print(f"Metrics comparison saved to: {metrics_path}")


# ==========================================
# 5. FEATURE IMPORTANCE
# ==========================================

print("\n========== FEATURE IMPORTANCE ==========")

feature_importance = pd.DataFrame({
    "Descriptor": X.columns,
    "Importance": original_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 most important descriptors:")
print(feature_importance.head(15).to_string(index=False))

top_features = feature_importance.head(15).sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["Descriptor"],
    top_features["Importance"],
    color="#8174A8",
    edgecolor="white"
)

ax.set_title(
    "Top 15 Most Important Peptide Descriptors",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Feature Importance", fontsize=11)
ax.set_ylabel("Descriptor", fontsize=11)

ax.grid(axis="x", linestyle="--", alpha=0.3)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

importance_path = PLOTS_DIR / "random_forest_feature_importance.png"

plt.savefig(importance_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print(f"Feature importance saved to: {importance_path}")


# ==========================================
# FINISHED
# ==========================================

print("\n========== RANDOM FOREST ANALYSIS FINISHED ==========")
