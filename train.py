"""
Improved phishing detection training pipeline
for DNS phishing detection thesis.
"""

import random
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from feature_extractor_v2 import (
    extract_features,
    FEATURE_NAMES,
    normalize
)

print("FEATURE COUNT =", len(FEATURE_NAMES))

# =========================================
# CONFIG
# =========================================

SAFE_FILE = "datasets/tranco_top1m.csv"

PHISHTANK_FILE = "datasets/phishtank.txt"

URLHAUS_FILE = "datasets/urlhaus.txt"

SEED = 42

TEST_SIZE = 0.2

SAFE_LIMIT = 30000

# =========================================
# RANDOM SEED
# =========================================

random.seed(SEED)
np.random.seed(SEED)

# =========================================
# LOAD SAFE DATASET
# =========================================

def load_safe_domains(limit=SAFE_LIMIT):

    safe = []

    with open(SAFE_FILE, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) > 1:
                domain = parts[1]
            else:
                domain = parts[0]

            safe.append(domain.lower())

            if len(safe) >= limit:
                break

    return safe

# =========================================
# LOAD PHISHING DATASETS
# =========================================

def load_phishing_domains():

    phishing = []

    # =====================
    # PHISHTANK
    # =====================

    with open(PHISHTANK_FILE, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if line:
                phishing.append(line)

    # =====================
    # URLHAUS
    # =====================

    with open(URLHAUS_FILE, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith("#"):
                continue

            phishing.append(line)

    return phishing

# =========================================
# REMOVE DUPLICATES
# =========================================

def deduplicate_domains(domains):

    seen = set()

    clean = []

    for domain in domains:

        normalized = normalize(domain)

        if normalized in seen:
            continue

        seen.add(normalized)

        clean.append(normalized)

    return clean

# =========================================
# FEATURE EXTRACTION
# =========================================

def build_dataset(domains, label):

    rows = []

    for domain in domains:

        try:

            normalized = normalize(domain)

            if "." not in normalized:
                continue

            features = extract_features(normalized)[0].tolist()

            features.append(label)

            rows.append(features)

        except Exception:
            pass

    return rows

# =========================================
# LOAD DATA
# =========================================

print("\n[INFO] Loading datasets...\n")

safe_domains = load_safe_domains()

phishing_domains = load_phishing_domains()

# =========================================
# CLEAN DATASETS
# =========================================

safe_domains = deduplicate_domains(safe_domains)

phishing_domains = deduplicate_domains(phishing_domains)

print("[INFO] Safe domains:", len(safe_domains))
print("[INFO] Phishing domains:", len(phishing_domains))

# =========================================
# BALANCE DATASET
# =========================================

min_size = min(len(safe_domains), len(phishing_domains))

safe_domains = random.sample(safe_domains, min_size)

phishing_domains = random.sample(phishing_domains, min_size)

print("\n[INFO] Balanced dataset size:", min_size)

# =========================================
# FEATURE ENGINEERING
# =========================================

print("\n[INFO] Extracting features...\n")

data = []

data.extend(build_dataset(safe_domains, 0))

data.extend(build_dataset(phishing_domains, 1))

# =========================================
# DATAFRAME
# =========================================

columns = FEATURE_NAMES + ["label"]

df = pd.DataFrame(data, columns=columns)

print(df.head())

# =========================================
# SPLIT
# =========================================

X = df.drop("label", axis=1)

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,

    stratify=y,

    random_state=SEED

)
# MODELS

models = {

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        class_weight="balanced"
    ),

    "GradientBoosting": GradientBoostingClassifier(
        random_state=SEED
    )
}

best_model = None

best_f1 = 0
# TRAINING

for name, model in models.items():

    print(f"\n==============================")
    print(f"TRAINING {name}")
    print(f"==============================")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(
        y_test,
        model.predict_proba(X_test)[:, 1]
    )

    print("\nClassification Report:\n")

    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:\n")

    print(confusion_matrix(y_test, y_pred))

    print("\nMetrics:")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    # =====================================
    # CROSS VALIDATION
    # =====================================

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    cv_scores = cross_val_score(

        model,
        X,
        y,

        cv=cv,

        scoring="f1"

    )

    print("\nCross Validation F1 Scores:")

    print(cv_scores)

    print("Average CV F1:", round(cv_scores.mean(), 4))

    # =====================================
    # BEST MODEL
    # =====================================

    if f1 > best_f1:

        best_f1 = f1

        best_model = model

# =========================================
# FEATURE IMPORTANCE
# =========================================

print("\n==============================")
print("FEATURE IMPORTANCE")
print("==============================")

if hasattr(best_model, "feature_importances_"):

    importance = pd.DataFrame({

        "Feature": FEATURE_NAMES,

        "Importance": best_model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(importance)

# =========================================
# SAVE MODEL
# =========================================

joblib.dump(best_model, "model.pkl")

print("\n[INFO] Best model saved successfully")