import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (

    classification_report,
    confusion_matrix,

    accuracy_score,
    precision_score,
    recall_score,
    f1_score,

    roc_auc_score,
    roc_curve

)

from sklearn.model_selection import train_test_split

from feature_extractor_v2 import (
    extract_features,
    FEATURE_NAMES,
    normalize
)

from data_set_loader import (
    load_safe_domains,
    load_phishing_domains
)

# =========================================
# CONFIG
# =========================================

SEED = 42

TEST_SIZE = 0.2

THRESHOLDS = [40, 50, 60, 65, 70, 80]

random.seed(SEED)
np.random.seed(SEED)

# =========================================
# LOAD MODEL
# =========================================

print("\n[INFO] Loading model...\n")

model = joblib.load("model.pkl")

# =========================================
# LOAD DATASETS
# =========================================

safe_domains = list(load_safe_domains())

phishing_domains = list(load_phishing_domains())

# =========================================
# BALANCE DATASET
# =========================================

min_size = min(

    len(safe_domains),
    len(phishing_domains)

)

safe_domains = random.sample(
    safe_domains,
    min_size
)

phishing_domains = random.sample(
    phishing_domains,
    min_size
)

# =========================================
# FEATURE EXTRACTION
# =========================================

data = []

def process_domains(domains, label):

    rows = []

    for domain in domains:

        try:

            domain = normalize(domain)

            features = extract_features(domain)[0].tolist()

            features.append(label)

            rows.append(features)

        except:
            pass

    return rows

data.extend(process_domains(safe_domains, 0))

data.extend(process_domains(phishing_domains, 1))

# =========================================
# DATAFRAME
# =========================================

columns = FEATURE_NAMES + ["label"]

df = pd.DataFrame(data, columns=columns)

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

# =========================================
# PREDICTIONS
# =========================================

y_pred = model.predict(X_test)

y_proba = model.predict_proba(X_test)[:, 1]

# =========================================
# CLASSIFICATION REPORT
# =========================================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================\n")

print(classification_report(y_test, y_pred))

# =========================================
# CONFUSION MATRIX
# =========================================

cm = confusion_matrix(y_test, y_pred)

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================\n")

print(cm)

# =========================================
# METRICS
# =========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_proba)

print("\n==============================")
print("METRICS")
print("==============================\n")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))

# =========================================
# THRESHOLD TESTING
# =========================================

print("\n==============================")
print("THRESHOLD ANALYSIS")
print("==============================\n")

for threshold in THRESHOLDS:

    binary_predictions = (

        y_proba >= (threshold / 100)

    ).astype(int)

    precision_t = precision_score(
        y_test,
        binary_predictions
    )

    recall_t = recall_score(
        y_test,
        binary_predictions
    )

    f1_t = f1_score(
        y_test,
        binary_predictions
    )

    print(

        f"Threshold {threshold}% -> "

        f"Precision={precision_t:.4f} | "

        f"Recall={recall_t:.4f} | "

        f"F1={f1_t:.4f}"

    )

# =========================================
# FEATURE IMPORTANCE
# =========================================

if hasattr(model, "feature_importances_"):

    print("\n==============================")
    print("FEATURE IMPORTANCE")
    print("==============================\n")

    importance = pd.DataFrame({

        "Feature": FEATURE_NAMES,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",
        ascending=False

    )

    print(importance)

# =========================================
# ROC CURVE
# =========================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_proba
)

plt.figure(figsize=(8, 6))

plt.plot(fpr, tpr)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.grid(True)

plt.show()