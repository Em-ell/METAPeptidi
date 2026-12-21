
from pathlib import Path

import pandas as pd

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
    classification_report
)


# ==========================================
# PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "results" / "amp_descriptors.csv"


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

    print(f"\n========== {model_name} RESULTS ==========")

    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions):.4f}")
    print(f"F1-score:  {f1_score(y_test, predictions):.4f}")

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


# ==========================================
# 1. RANDOM FOREST - ORIGINAL DESCRIPTORS
# ==========================================

print("\n========== ORIGINAL DESCRIPTORS ==========")

original_model = create_random_forest()

original_model.fit(X_train, y_train)

evaluate_model(
    original_model,
    X_test,
    y_test,
    "RANDOM FOREST - ORIGINAL DESCRIPTORS"
)


# ==========================================
# 2. RANDOM FOREST - PCA DESCRIPTORS
# ==========================================

print("\n========== PCA DESCRIPTORS ==========")

# Scale data using training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Fit PCA using training data only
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

evaluate_model(
    pca_model,
    X_test_pca,
    y_test,
    "RANDOM FOREST - PCA DESCRIPTORS"
)
