"""
main.py - Main Entry Point
============================
Orchestrates the complete multimodal deep learning pipeline:
  1. Load and preprocess data (CSV + Images)
  2. Train 5 Deep Learning models (Brain MRI classification)
  3. Train 5 Machine Learning models (Stroke prediction)
  4. Run multimodal fusion experiments
  5. Build experiment matrix
  6. Generate all evaluation plots
  7. Print best model selection summary

Usage:
  python main.py
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# ─── Set seeds before importing TensorFlow ──────────────────────
import numpy as np
np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF warnings

# ─── Import project modules ────────────────────────────────────
from config import RESULTS_DIR, RANDOM_SEED
from preprocessing import preprocess_csv_full, preprocess_images_split
from dl_models import train_all_dl_models, DL_MODEL_BUILDERS, train_dl_model
from ml_models import train_all_ml_models
from fusion import run_all_fusions
from experiments import create_experiment_matrix, identify_best_models
from evaluation import run_all_evaluations


def print_banner():
    """Print project banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   🧠  MULTIMODAL DEEP LEARNING SYSTEM                           ║
║       Early Detection of Chronic Diseases                        ║
║                                                                  ║
║   📊 CSV: Stroke Prediction (5 ML Models)                       ║
║   🖼️  MRI: Brain Tumor Classification (5 DL Models)             ║
║   🔗 Multimodal Fusion (3 Techniques)                           ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    start_time = time.time()
    print_banner()

    # ═══════════════════════════════════════════════════════════════
    # PART 1: DATA PREPROCESSING
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 1: DATA PREPROCESSING")
    print("█"*60)

    # CSV Preprocessing (5 techniques applied)
    print("\n── CSV Data ──")
    X_train_csv, X_test_csv, y_train_csv, y_test_csv = preprocess_csv_full(
        scaler_type='standard',
        feature_method='selectkbest',
        handle_outliers=True
    )

    # Image Preprocessing (5 techniques applied)
    print("\n── Image Data ──")
    X_train_img, X_test_img, y_train_img, y_test_img, class_names = preprocess_images_split(
        apply_histogram_eq=True,
        grayscale=False
    )

    print(f"\n  ✓ CSV preprocessed: Train={X_train_csv.shape}, Test={X_test_csv.shape}")
    print(f"  ✓ Images preprocessed: Train={X_train_img.shape}, Test={X_test_img.shape}")

    # ═══════════════════════════════════════════════════════════════
    # PART 2: DEEP LEARNING MODELS (5 Models)
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 2: DEEP LEARNING MODELS")
    print("█"*60)

    dl_results = train_all_dl_models(
        X_train_img, y_train_img,
        X_test_img, y_test_img
    )

    # ═══════════════════════════════════════════════════════════════
    # PART 3: MACHINE LEARNING MODELS (5 Models)
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 3: MACHINE LEARNING MODELS")
    print("█"*60)

    ml_results = train_all_ml_models(
        X_train_csv, y_train_csv,
        X_test_csv, y_test_csv,
        use_smote=True
    )

    # ═══════════════════════════════════════════════════════════════
    # PART 4: MULTIMODAL FUSION
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 4: MULTIMODAL FUSION")
    print("█"*60)

    # Get best DL model's predictions for fusion
    best_dl_name = max(dl_results, key=lambda k: dl_results[k]['val_accuracy'])
    best_dl = dl_results[best_dl_name]

    # Get best ML model's predictions for fusion
    best_ml_name = max(ml_results, key=lambda k: ml_results[k]['accuracy'])
    best_ml = ml_results[best_ml_name]

    # Prepare probabilities for fusion
    # DL: use model to get predictions on training data for meta-classifier
    dl_train_proba = best_dl['model'].predict(X_train_img, verbose=0)
    dl_test_proba = best_dl['pred_proba']

    # ML: get probabilities
    ml_test_proba = best_ml['pred_proba']
    # Generate train probabilities for meta-classifier
    if hasattr(best_ml['best_model'], 'predict_proba'):
        ml_train_proba = best_ml['best_model'].predict_proba(X_train_csv)[:, 1]
    else:
        ml_train_proba = best_ml['best_model'].decision_function(X_train_csv)

    # Get true labels (using DL labels for fusion evaluation)
    dl_train_labels = np.argmax(y_train_img, axis=1)
    dl_test_labels = np.argmax(y_test_img, axis=1)

    # Run all fusion techniques
    fusion_results = run_all_fusions(
        dl_results=best_dl,
        ml_results=best_ml,
        dl_train_proba=dl_train_proba,
        dl_test_proba=dl_test_proba,
        ml_train_proba=ml_train_proba,
        ml_test_proba=ml_test_proba,
        dl_train_labels=dl_train_labels,
        dl_test_labels=dl_test_labels
    )

    # ═══════════════════════════════════════════════════════════════
    # PART 5: EXPERIMENT MATRIX
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 5: EXPERIMENT MATRIX")
    print("█"*60)

    experiment_df = create_experiment_matrix(dl_results, ml_results, fusion_results)

    # ═══════════════════════════════════════════════════════════════
    # PART 6: EVALUATION & VISUALIZATION
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 6: EVALUATION & VISUALIZATION")
    print("█"*60)

    run_all_evaluations(dl_results, ml_results, y_test_csv, experiment_df)

    # ═══════════════════════════════════════════════════════════════
    # PART 7: BEST MODEL SELECTION
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "█"*60)
    print("  PART 7: BEST MODEL SELECTION")
    print("█"*60)

    best_results = identify_best_models(experiment_df, dl_results, ml_results, fusion_results)

    # ═══════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════════
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print("\n" + "═"*60)
    print("  ✅ PIPELINE COMPLETE")
    print("═"*60)
    print(f"""
  ⏱️  Total Time: {minutes}m {seconds}s

  📁 Results saved in: {RESULTS_DIR}
     ├── accuracy_comparison.png
     ├── training_curves.png
     ├── confusion_matrices_dl.png
     ├── confusion_matrices_ml.png
     ├── roc_curves_ml.png
     ├── roc_curves_dl.png
     ├── experiment_heatmap.png
     └── experiment_matrix.csv

  🏆 BEST MODELS:
     ├── DL: {best_results.get('best_dl', {}).get('name', 'N/A')} ({best_results.get('best_dl', {}).get('accuracy', 0):.4f})
     ├── ML: {best_results.get('best_ml', {}).get('name', 'N/A')} ({best_results.get('best_ml', {}).get('accuracy', 0):.4f})
     └── Fusion: {best_results.get('best_fusion', {}).get('name', 'N/A')} ({best_results.get('best_fusion', {}).get('accuracy', 0):.4f})
    """)

    return dl_results, ml_results, fusion_results, experiment_df, best_results


if __name__ == "__main__":
    main()
