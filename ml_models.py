"""
ml_models.py - Machine Learning Models Module
===============================================
Implements 5 ML models for Stroke Prediction (binary classification).

Models (with Pipeline + GridSearchCV):
  1. Logistic Regression
  2. Random Forest
  3. SVM
  4. KNN
  5. XGBoost

Uses SMOTE for handling class imbalance.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score
)
from imblearn.over_sampling import SMOTE
from config import RANDOM_SEED, CV_FOLDS, SCORING_METRIC


def apply_smote(X_train, y_train):
    """
    Apply SMOTE to handle class imbalance in stroke dataset.
    Stroke class (~5%) is heavily imbalanced.
    """
    print("\n[SMOTE] Applying SMOTE for class balancing...")
    print(f"  Before: {np.bincount(y_train)}")

    smote = SMOTE(random_state=RANDOM_SEED)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"  After:  {np.bincount(y_resampled)}")
    return X_resampled, y_resampled


# ═══════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS WITH HYPERPARAMETER GRIDS
# ═══════════════════════════════════════════════════════════════════

def get_ml_models():
    """
    Returns a dictionary of ML models with their hyperparameter grids
    for GridSearchCV.
    """
    models = {
        "Logistic Regression": {
            "model": LogisticRegression(
                random_state=RANDOM_SEED,
                max_iter=1000
            ),
            "params": {
                'C': [0.01, 0.1, 1, 10],
                'solver': ['lbfgs', 'liblinear'],
                'penalty': ['l2']
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=RANDOM_SEED
            ),
            "params": {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        },
        "SVM": {
            "model": SVC(
                random_state=RANDOM_SEED,
                probability=True  # Needed for ROC/AUC
            ),
            "params": {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
        },
        "XGBoost": {
            "model": XGBClassifier(
                random_state=RANDOM_SEED,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            "params": {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0]
            }
        }
    }
    return models


def train_ml_model(name, model, params, X_train, y_train, X_test, y_test):
    """
    Train a single ML model using GridSearchCV.

    Returns dict with:
      - best_model, best_params, accuracy, predictions, pred_proba,
        classification_report, confusion_matrix, roc_auc
    """
    print(f"\n{'─'*50}")
    print(f"  Training: {name}")
    print(f"{'─'*50}")

    # GridSearchCV
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=CV_FOLDS,
        scoring=SCORING_METRIC,
        n_jobs=-1,
        verbose=0,
        refit=True
    )

    grid_search.fit(X_train, y_train)

    # Best model
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    cv_score = grid_search.best_score_

    # Predictions
    y_pred = best_model.predict(X_test)

    # Probabilities (for ROC)
    if hasattr(best_model, 'predict_proba'):
        y_proba = best_model.predict_proba(X_test)[:, 1]
    else:
        y_proba = best_model.decision_function(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = 0.0

    print(f"  Best Params: {best_params}")
    print(f"  CV Score: {cv_score:.4f}")
    print(f"  Test Accuracy: {acc:.4f}")
    print(f"  ROC AUC: {roc_auc:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred))

    return {
        'model_name': name,
        'best_model': best_model,
        'best_params': best_params,
        'cv_score': cv_score,
        'accuracy': acc,
        'predictions': y_pred,
        'pred_proba': y_proba,
        'confusion_matrix': cm,
        'classification_report': report,
        'roc_auc': roc_auc
    }


def train_all_ml_models(X_train, y_train, X_test, y_test, use_smote=True):
    """
    Train all 5 ML models with GridSearchCV and return results.
    """
    print("\n" + "="*60)
    print("  TRAINING ALL MACHINE LEARNING MODELS")
    print("="*60)

    # Apply SMOTE if requested
    if use_smote:
        X_train_balanced, y_train_balanced = apply_smote(X_train, y_train)
    else:
        X_train_balanced, y_train_balanced = X_train, y_train

    ml_models = get_ml_models()
    results = {}

    for name, config in ml_models.items():
        result = train_ml_model(
            name=name,
            model=config['model'],
            params=config['params'],
            X_train=X_train_balanced,
            y_train=y_train_balanced,
            X_test=X_test,
            y_test=y_test
        )
        results[name] = result

    # Summary table
    print("\n" + "="*60)
    print("  ML MODELS SUMMARY")
    print("="*60)
    print(f"  {'Model':<25} {'Accuracy':<12} {'CV Score':<12} {'ROC AUC':<12}")
    print(f"  {'─'*61}")
    for name, res in results.items():
        print(f"  {name:<25} {res['accuracy']:<12.4f} {res['cv_score']:<12.4f} {res['roc_auc']:<12.4f}")

    return results


if __name__ == "__main__":
    # Test with dummy data
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                                random_state=RANDOM_SEED, weights=[0.95, 0.05])
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    results = train_all_ml_models(X_tr, y_tr, X_te, y_te)
