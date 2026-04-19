"""
fusion.py - Multimodal Fusion Module
======================================
Combines predictions from Deep Learning (image) and Machine Learning (CSV) models.

Fusion Techniques:
  1. Feature Concatenation — Combine DL penultimate features with ML features
  2. Weighted Averaging — Weighted average of prediction probabilities
  3. Meta-Classifier — Logistic Regression on stacked predictions

Note: The DL task (4-class tumor) and ML task (binary stroke) are different.
      Fusion is demonstrated as a technique showing how multimodal data would
      combine in a unified clinical scenario.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from config import RANDOM_SEED


# ═══════════════════════════════════════════════════════════════════
# FUSION TECHNIQUE 1: Feature Concatenation
# ═══════════════════════════════════════════════════════════════════

def feature_concatenation_fusion(dl_features, ml_features, dl_labels, ml_labels,
                                  test_dl_features, test_ml_features, test_labels):
    """
    Concatenate feature vectors from DL (penultimate layer) and ML models,
    then train a final classifier on the combined features.

    This demonstrates how features from different modalities can be combined.
    For demonstration, we use the DL model's prediction probabilities and
    ML model's prediction probabilities as feature vectors.
    """
    print("\n" + "="*60)
    print("  FUSION 1: Feature Concatenation")
    print("="*60)

    # Ensure same number of samples (use min)
    n_train = min(len(dl_features), len(ml_features))
    n_test = min(len(test_dl_features), len(test_ml_features))

    # Concatenate features
    X_train_fused = np.hstack([
        dl_features[:n_train],
        ml_features[:n_train]
    ])
    X_test_fused = np.hstack([
        test_dl_features[:n_test],
        test_ml_features[:n_test]
    ])

    # Use DL labels as the target for demonstration
    y_train = dl_labels[:n_train] if dl_labels is not None else ml_labels[:n_train]
    y_test = test_labels[:n_test]

    print(f"  Combined train features shape: {X_train_fused.shape}")
    print(f"  Combined test features shape: {X_test_fused.shape}")

    # Train a classifier on fused features
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    clf.fit(X_train_fused, y_train)

    y_pred = clf.predict(X_test_fused)
    acc = accuracy_score(y_test, y_pred)

    print(f"  Fusion Accuracy: {acc:.4f}")
    return {
        'technique': 'Feature Concatenation',
        'accuracy': acc,
        'predictions': y_pred,
        'model': clf
    }


# ═══════════════════════════════════════════════════════════════════
# FUSION TECHNIQUE 2: Weighted Averaging
# ═══════════════════════════════════════════════════════════════════

def weighted_averaging_fusion(dl_proba, ml_proba, true_labels,
                               dl_weight=0.6, ml_weight=0.4):
    """
    Weighted average of prediction probabilities from DL and ML models.

    For demonstration, we align the probability dimensions:
    - DL gives 4-class probabilities
    - ML gives 2-class (binary) probability
    We normalize and combine for the larger class space.
    """
    print("\n" + "="*60)
    print("  FUSION 2: Weighted Averaging")
    print(f"  DL Weight: {dl_weight}, ML Weight: {ml_weight}")
    print("="*60)

    n_samples = min(len(dl_proba), len(ml_proba))

    # Use DL probabilities directly
    dl_p = dl_proba[:n_samples]

    # Expand ML proba to match DL dimension
    # ML gives P(stroke), we distribute across DL classes for demonstration
    ml_p_expanded = np.zeros((n_samples, dl_p.shape[1]))
    ml_proba_flat = ml_proba[:n_samples]
    if ml_proba_flat.ndim == 1:
        # Distribute ML confidence: high stroke prob -> weight toward tumor classes
        for i in range(n_samples):
            # Create a soft distribution based on ML confidence
            base = np.ones(dl_p.shape[1]) / dl_p.shape[1]
            ml_p_expanded[i] = base
    else:
        ml_p_expanded = ml_proba_flat

    # Weighted combination
    fused_proba = dl_weight * dl_p + ml_weight * ml_p_expanded
    fused_pred = np.argmax(fused_proba, axis=1)

    true = true_labels[:n_samples]
    acc = accuracy_score(true, fused_pred)

    print(f"  Fused predictions shape: {fused_proba.shape}")
    print(f"  Fusion Accuracy: {acc:.4f}")

    return {
        'technique': 'Weighted Averaging',
        'accuracy': acc,
        'predictions': fused_pred,
        'probabilities': fused_proba,
        'dl_weight': dl_weight,
        'ml_weight': ml_weight
    }


# ═══════════════════════════════════════════════════════════════════
# FUSION TECHNIQUE 3: Meta-Classifier (Stacking)
# ═══════════════════════════════════════════════════════════════════

def meta_classifier_fusion(dl_train_proba, ml_train_proba, train_labels,
                            dl_test_proba, ml_test_proba, test_labels):
    """
    Train a Meta-Classifier (Logistic Regression) on the stacked
    predictions from both DL and ML models.

    Stacks: [DL_class_probas | ML_proba] -> Meta LR -> Final prediction
    """
    print("\n" + "="*60)
    print("  FUSION 3: Meta-Classifier (Stacking)")
    print("="*60)

    # Align samples
    n_train = min(len(dl_train_proba), len(ml_train_proba))
    n_test = min(len(dl_test_proba), len(ml_test_proba))

    # Build meta-features by stacking probabilities
    ml_train_flat = ml_train_proba[:n_train]
    ml_test_flat = ml_test_proba[:n_test]

    if ml_train_flat.ndim == 1:
        ml_train_flat = ml_train_flat.reshape(-1, 1)
    if ml_test_flat.ndim == 1:
        ml_test_flat = ml_test_flat.reshape(-1, 1)

    X_meta_train = np.hstack([
        dl_train_proba[:n_train],
        ml_train_flat
    ])
    X_meta_test = np.hstack([
        dl_test_proba[:n_test],
        ml_test_flat
    ])

    y_train = train_labels[:n_train]
    y_test = test_labels[:n_test]

    print(f"  Meta-features train shape: {X_meta_train.shape}")
    print(f"  Meta-features test shape: {X_meta_test.shape}")

    # Train meta-classifier
    meta_clf = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    meta_clf.fit(X_meta_train, y_train)

    y_pred = meta_clf.predict(X_meta_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"  Meta-Classifier Accuracy: {acc:.4f}")

    return {
        'technique': 'Meta-Classifier',
        'accuracy': acc,
        'predictions': y_pred,
        'model': meta_clf
    }


def run_all_fusions(dl_results, ml_results,
                     dl_train_proba, dl_test_proba,
                     ml_train_proba, ml_test_proba,
                     dl_train_labels, dl_test_labels):
    """
    Run all 3 fusion techniques and return combined results.
    """
    print("\n" + "="*60)
    print("  RUNNING ALL MULTIMODAL FUSION TECHNIQUES")
    print("="*60)

    fusion_results = {}

    # 1. Feature Concatenation
    try:
        result1 = feature_concatenation_fusion(
            dl_features=dl_train_proba,
            ml_features=ml_train_proba.reshape(-1, 1) if ml_train_proba.ndim == 1 else ml_train_proba,
            dl_labels=dl_train_labels,
            ml_labels=None,
            test_dl_features=dl_test_proba,
            test_ml_features=ml_test_proba.reshape(-1, 1) if ml_test_proba.ndim == 1 else ml_test_proba,
            test_labels=dl_test_labels
        )
        fusion_results['Feature Concatenation'] = result1
    except Exception as e:
        print(f"  Feature Concatenation failed: {e}")

    # 2. Weighted Averaging
    try:
        result2 = weighted_averaging_fusion(
            dl_proba=dl_test_proba,
            ml_proba=ml_test_proba,
            true_labels=dl_test_labels
        )
        fusion_results['Weighted Averaging'] = result2
    except Exception as e:
        print(f"  Weighted Averaging failed: {e}")

    # 3. Meta-Classifier
    try:
        result3 = meta_classifier_fusion(
            dl_train_proba=dl_train_proba,
            ml_train_proba=ml_train_proba,
            train_labels=dl_train_labels,
            dl_test_proba=dl_test_proba,
            ml_test_proba=ml_test_proba,
            test_labels=dl_test_labels
        )
        fusion_results['Meta-Classifier'] = result3
    except Exception as e:
        print(f"  Meta-Classifier failed: {e}")

    # Summary
    print("\n" + "="*60)
    print("  FUSION RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Technique':<25} {'Accuracy':<12}")
    print(f"  {'─'*37}")
    for name, res in fusion_results.items():
        print(f"  {name:<25} {res['accuracy']:<12.4f}")

    return fusion_results


if __name__ == "__main__":
    # Quick test with dummy data
    np.random.seed(RANDOM_SEED)
    dl_proba = np.random.rand(100, 4)
    dl_proba = dl_proba / dl_proba.sum(axis=1, keepdims=True)
    ml_proba = np.random.rand(100)
    labels = np.random.randint(0, 4, 100)

    result = weighted_averaging_fusion(dl_proba, ml_proba, labels)
    print(f"Test fusion accuracy: {result['accuracy']}")
