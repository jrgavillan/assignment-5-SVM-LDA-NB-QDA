# -*- coding: utf-8 -*-
"""
Obesity Risk Multi-class Prediction - Model Training and Kaggle Submission
"""

# Basic imports
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# 1. Load data
base_path = Path(r"C:\Users\jrgav\Downloads")  # Correct path
train_path = base_path / "train.csv"
test_path  = base_path / "test.csv"

train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

print("\n=== Columns in training set ===")
print(train.columns)

# Make sure the target exists
print("\n=== Target distribution (NObeyesdad) ===")
print(train["NObeyesdad"].value_counts())

# 2. Define features and target

target_col = "NObeyesdad"

X = train.drop(columns=[target_col, "id"])
y = train[target_col]

X_test_full = test.drop(columns=["id"])

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# 3. Preprocessing pipeline

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# Train/validation split
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# 4. Helper function for evaluation

def evaluate_model(model, model_name):
    """
    Fit model within a pipeline, print CV and holdout scores.
    """
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train,
                                cv=cv, scoring="accuracy", n_jobs=-1)

    print(f"\n=== {model_name} ===")
    print(f"CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Fit on train, evaluate on validation
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_valid)

    print("Validation accuracy:", accuracy_score(y_valid, y_pred))
    print("Classification report:\n", classification_report(y_valid, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_valid, y_pred))

    return pipe

# 5. Models

# 1) Multinomial Logistic Regression
log_reg = LogisticRegression(
    multi_class="multinomial",
    solver="lbfgs",
    max_iter=2000,
    n_jobs=-1
)
log_reg_pipe = evaluate_model(log_reg, "Multinomial Logistic Regression")

# 2) Linear Discriminant Analysis
lda = LinearDiscriminantAnalysis()
lda_pipe = evaluate_model(lda, "Linear Discriminant Analysis")

# Optional QDA:
# qda = QuadraticDiscriminantAnalysis()
# qda_pipe = evaluate_model(qda, "Quadratic Discriminant Analysis")

# 3) Naïve Bayes
nb = GaussianNB()
nb_pipe = evaluate_model(nb, "Naive Bayes (GaussianNB)")

# 4) Support Vector Machine
svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)
svm_pipe = evaluate_model(svm, "Support Vector Machine (RBF kernel)")

# 6. Choose best model & fit on full data

best_model_pipe = svm_pipe  # or whichever scored highest

best_model_pipe.fit(X, y)

# -----------------------
# 7. Generate Kaggle submission
# -----------------------
test_preds = best_model_pipe.predict(X_test_full)

submission = pd.DataFrame({
    "id": test["id"],
    "NObeyesdad": test_preds
})

sub_path = base_path / "submission_obesity_multiclass.csv"
submission.to_csv(sub_path, index=False)

print("\nSaved submission to:", sub_path)
print(submission.head())
