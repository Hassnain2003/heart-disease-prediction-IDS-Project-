#!/usr/bin/env python3
"""Train models for Heart Disease prediction with hyperparameter tuning.
Saves tuned models and scaler to `model/`.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def main():
    base = Path(__file__).resolve().parent
    csv_path = base / "heart.csv"
    model_dir = base / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}. Place heart.csv next to train_model.py")
        return

    df = pd.read_csv(csv_path)

    # Print and fix target mapping
    print("Target distribution before fix:")
    print(df["target"].value_counts())

    # Heuristic: if thalach correlates positively with target, invert mapping
    corr_thalach = None
    try:
        corr_thalach = df["thalach"].corr(df["target"])
    except Exception:
        corr_thalach = None

    if corr_thalach is not None and corr_thalach > 0:
        print(f"Detected positive correlation thalach->target ({corr_thalach:.3f}), inverting target mapping.")
        df["target"] = df["target"].apply(lambda x: 1 - int(x))
    else:
        unique_vals = sorted(df["target"].unique())
        if any(v not in (0, 1) for v in unique_vals):
            print("Non-binary target values detected; mapping >0 to 1 (disease).")
            df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

    print("Target distribution after fix:")
    print(df["target"].value_counts())

    # Impute missing values if any
    if df.isnull().any().any():
        df = df.fillna(df.median(numeric_only=True))
        print("Filled missing values with median.")
    else:
        print("No missing values found.")

    # Remove duplicates
    dup_before = df.shape[0]
    df = df.drop_duplicates()
    dup_after = df.shape[0]
    if dup_after < dup_before:
        print(f"Dropped {dup_before - dup_after} duplicate rows")

    # Features & target
    feature_order = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ]

    X = df[feature_order]
    y = df["target"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Scale features (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_scaled = scaler.transform(X)
    scaler_path = model_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler to {scaler_path}")

    # Hyperparameter tuning: Random Forest via GridSearchCV
    rf_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    print("Running GridSearchCV for RandomForest...")
    rf_grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    rf_grid_search.fit(X_train_scaled, y_train)
    best_rf = rf_grid_search.best_estimator_
    print("Best RF Parameters:", rf_grid_search.best_params_)

    # Hyperparameter tuning: Logistic Regression via GridSearchCV
    param_grid_lr = {
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["liblinear", "lbfgs"],
        "max_iter": [1000],
    }

    print("Running GridSearchCV for LogisticRegression...")
    lr_grid_search = GridSearchCV(
        LogisticRegression(random_state=42),
        param_grid_lr,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    lr_grid_search.fit(X_train_scaled, y_train)
    best_lr = lr_grid_search.best_estimator_
    print("Best LR Parameters:", lr_grid_search.best_params_)

    # 5-fold cross validation on the scaled full dataset
    rf_cv = cross_val_score(best_rf, X_scaled, y, cv=5, scoring="accuracy")
    lr_cv = cross_val_score(best_lr, X_scaled, y, cv=5, scoring="accuracy")
    print(f"Random Forest CV: {rf_cv.mean():.3f} +/- {rf_cv.std():.3f}")
    print(f"Logistic Regression CV: {lr_cv.mean():.3f} +/- {lr_cv.std():.3f}")

    # Predictions (train/test) with tuned models
    rf_pred_train = best_rf.predict(X_train_scaled)
    rf_pred = best_rf.predict(X_test_scaled)
    lr_pred_train = best_lr.predict(X_train_scaled)
    lr_pred = best_lr.predict(X_test_scaled)

    def eval_and_print(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        print(f"\n{name} Metrics:")
        print("Accuracy:", acc)
        print("Precision:", prec)
        print("Recall:", rec)
        print("F1:", f1)
        print("\nClassification Report:\n", classification_report(y_true, y_pred))
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

    print("\n--- Random Forest (train) ---")
    rf_train_scores = eval_and_print("Random Forest (train)", y_train, rf_pred_train)
    print("\n--- Random Forest (test) ---")
    rf_test_scores = eval_and_print("Random Forest (test)", y_test, rf_pred)

    print("\n--- Logistic Regression (train) ---")
    lr_train_scores = eval_and_print("Logistic Regression (train)", y_train, lr_pred_train)
    print("\n--- Logistic Regression (test) ---")
    lr_test_scores = eval_and_print("Logistic Regression (test)", y_test, lr_pred)

    # Save confusion matrices
    rf_cm = confusion_matrix(y_test, rf_pred)
    lr_cm = confusion_matrix(y_test, lr_pred)
    sns.set()
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Random Forest Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    rf_cm_file = base / "confusion_matrix_rf.png"
    fig.tight_layout()
    fig.savefig(rf_cm_file)
    plt.close(fig)
    print(f"Saved {rf_cm_file}")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(lr_cm, annot=True, fmt="d", cmap="Greens", ax=ax)
    ax.set_title("Logistic Regression Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    lr_cm_file = base / "confusion_matrix_lr.png"
    fig.tight_layout()
    fig.savefig(lr_cm_file)
    plt.close(fig)
    print(f"Saved {lr_cm_file}")

    # Final comparison table and winner selection based on CV accuracy
    rf_cv_mean = float(rf_cv.mean())
    lr_cv_mean = float(lr_cv.mean())
    rf_test_acc = float(rf_test_scores["accuracy"])
    lr_test_acc = float(lr_test_scores["accuracy"])

    comparison_table = pd.DataFrame(
        {
            "Model": ["Random Forest (tuned)", "Logistic Reg (tuned)"],
            "Test Accuracy": [f"{rf_test_acc * 100:.1f}%", f"{lr_test_acc * 100:.1f}%"],
            "CV Accuracy": [f"{rf_cv_mean * 100:.1f}%", f"{lr_cv_mean * 100:.1f}%"],
        }
    )
    print("\nFinal Comparison Table:")
    print(comparison_table.to_string(index=False))

    if rf_cv_mean >= lr_cv_mean:
        best = best_rf
        best_name = "Random Forest"
        winner_cv = rf_cv_mean
    else:
        best = best_lr
        best_name = "Logistic Regression"
        winner_cv = lr_cv_mean

    print(f"Winner: {best_name}")

    # Save tuned models and best model
    rf_path = model_dir / "random_forest_model.pkl"
    lr_path = model_dir / "logistic_regression_model.pkl"
    best_path = model_dir / "best_model.pkl"
    joblib.dump(best_rf, rf_path)
    joblib.dump(best_lr, lr_path)
    joblib.dump(best, best_path)
    print(f"Saved Random Forest to {rf_path}")
    print(f"Saved Logistic Regression to {lr_path}")
    print(f"Saved selected best model ({best_name}) to {best_path}")

    # Determine recommended decision thresholds on test set
    try:
        probs = best.predict_proba(X_test_scaled)[:, 1]
        thresholds = np.linspace(0.0, 1.0, 101)
        best_f1 = -1
        best_thresh = 0.5
        thresh_for_recall = None
        for t in thresholds:
            preds_t = (probs >= t).astype(int)
            f1t = f1_score(y_test, preds_t)
            rec_t = recall_score(y_test, preds_t)
            if f1t > best_f1:
                best_f1 = f1t
                best_thresh = float(t)
            if thresh_for_recall is None and rec_t >= 0.85:
                thresh_for_recall = float(t)
        if thresh_for_recall is None:
            thresh_for_recall = 0.5
        thresh_info = {"recommended_threshold": best_thresh, "threshold_for_recall_0_85": thresh_for_recall}
        joblib.dump(thresh_info, model_dir / "thresholds.pkl")
        print(f"Saved thresholds: {thresh_info}")
    except Exception:
        print("Could not compute thresholds for best model.")

    # Print sample predictions on test set
    print("\nSample test predictions (first 10):")
    try:
        probs = best.predict_proba(X_test_scaled)
    except Exception:
        probs = None

    for i in range(min(10, X_test.shape[0])):
        true = int(y_test.iloc[i]) if hasattr(y_test, "iloc") else int(y_test[i])
        pred_i = int(best.predict(X_test_scaled[i].reshape(1, -1))[0])
        prob_str = f" probs={probs[i].tolist()}" if probs is not None else ""
        print(f"idx={i} true={true} pred={pred_i}{prob_str}")

    print("Model saved successfully to model/")


if __name__ == "__main__":
    main()
