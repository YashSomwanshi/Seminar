"""
evaluation.py - Evaluation & Visualization Module
===================================================
Generates all plots and evaluation metrics:
  1. Accuracy comparison bar chart (DL + ML models)
  2. Training vs Validation accuracy/loss curves (DL models)
  3. Confusion matrices (heatmaps)
  4. ROC curves (ML binary + DL multi-class)
  5. Experiment matrix heatmap
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    classification_report
)
from sklearn.preprocessing import label_binarize
from config import RESULTS_DIR, IMAGE_CLASSES


# Set global plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
FIGSIZE = (12, 8)
DPI = 150


# ═══════════════════════════════════════════════════════════════════
# 1. ACCURACY COMPARISON BAR CHART
# ═══════════════════════════════════════════════════════════════════

def plot_accuracy_comparison(dl_results, ml_results, save=True):
    """
    Bar chart comparing accuracy of all DL and ML models.
    """
    print("\n[PLOT] Accuracy Comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # DL Models
    dl_names = list(dl_results.keys())
    dl_accs = [dl_results[n]['val_accuracy'] for n in dl_names]

    colors_dl = sns.color_palette("viridis", len(dl_names))
    bars1 = axes[0].barh(dl_names, dl_accs, color=colors_dl, edgecolor='white', height=0.5)
    axes[0].set_xlabel('Accuracy', fontsize=12)
    axes[0].set_title('Deep Learning Models - Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1)
    for bar, acc in zip(bars1, dl_accs):
        axes[0].text(acc + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{acc:.4f}', va='center', fontsize=10, fontweight='bold')

    # ML Models
    ml_names = list(ml_results.keys())
    ml_accs = [ml_results[n]['accuracy'] for n in ml_names]

    colors_ml = sns.color_palette("magma", len(ml_names))
    bars2 = axes[1].barh(ml_names, ml_accs, color=colors_ml, edgecolor='white', height=0.5)
    axes[1].set_xlabel('Accuracy', fontsize=12)
    axes[1].set_title('Machine Learning Models - Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlim(0, 1)
    for bar, acc in zip(bars2, ml_accs):
        axes[1].text(acc + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{acc:.4f}', va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "accuracy_comparison.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# 2. TRAINING VS VALIDATION CURVES
# ═══════════════════════════════════════════════════════════════════

def plot_training_curves(dl_results, save=True):
    """
    Plot training vs validation accuracy and loss for each DL model.
    """
    print("\n[PLOT] Training vs Validation Curves...")

    n_models = len(dl_results)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 5 * n_models))

    if n_models == 1:
        axes = axes.reshape(1, -1)

    for idx, (name, res) in enumerate(dl_results.items()):
        history = res['history']

        # Accuracy
        axes[idx, 0].plot(history.history['accuracy'], label='Train Accuracy',
                          linewidth=2, color='#2196F3')
        axes[idx, 0].plot(history.history['val_accuracy'], label='Val Accuracy',
                          linewidth=2, color='#FF5722', linestyle='--')
        axes[idx, 0].set_title(f'{name} - Accuracy', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('Epoch')
        axes[idx, 0].set_ylabel('Accuracy')
        axes[idx, 0].legend(loc='lower right')
        axes[idx, 0].grid(True, alpha=0.3)

        # Loss
        axes[idx, 1].plot(history.history['loss'], label='Train Loss',
                          linewidth=2, color='#2196F3')
        axes[idx, 1].plot(history.history['val_loss'], label='Val Loss',
                          linewidth=2, color='#FF5722', linestyle='--')
        axes[idx, 1].set_title(f'{name} - Loss', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('Epoch')
        axes[idx, 1].set_ylabel('Loss')
        axes[idx, 1].legend(loc='upper right')
        axes[idx, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "training_curves.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# 3. CONFUSION MATRICES
# ═══════════════════════════════════════════════════════════════════

def plot_confusion_matrices_dl(dl_results, class_names=None, save=True):
    """
    Plot confusion matrices for all DL models.
    """
    print("\n[PLOT] DL Confusion Matrices...")

    if class_names is None:
        class_names = IMAGE_CLASSES

    n_models = len(dl_results)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))

    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (name, res) in enumerate(dl_results.items()):
        cm = confusion_matrix(res['true_labels'], res['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    ax=axes[idx], cbar_kws={'shrink': 0.8})
        axes[idx].set_title(f'{name}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    # Hide empty subplots
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Deep Learning Models - Confusion Matrices',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "confusion_matrices_dl.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


def plot_confusion_matrices_ml(ml_results, save=True):
    """
    Plot confusion matrices for all ML models.
    """
    print("\n[PLOT] ML Confusion Matrices...")

    n_models = len(ml_results)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))

    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    labels = ['No Stroke', 'Stroke']

    for idx, (name, res) in enumerate(ml_results.items()):
        cm = res['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                    xticklabels=labels, yticklabels=labels,
                    ax=axes[idx], cbar_kws={'shrink': 0.8})
        axes[idx].set_title(f'{name}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Machine Learning Models - Confusion Matrices',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "confusion_matrices_ml.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# 4. ROC CURVES
# ═══════════════════════════════════════════════════════════════════

def plot_roc_curves_ml(ml_results, y_test, save=True):
    """
    Plot ROC curves for all ML models (binary classification).
    """
    print("\n[PLOT] ML ROC Curves...")

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = sns.color_palette("husl", len(ml_results))

    for idx, (name, res) in enumerate(ml_results.items()):
        y_proba = res['pred_proba']
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=colors[idx], linewidth=2,
                label=f'{name} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - ML Models (Stroke Prediction)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        path = os.path.join(RESULTS_DIR, "roc_curves_ml.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


def plot_roc_curves_dl(dl_results, n_classes=4, class_names=None, save=True):
    """
    Plot ROC curves for DL models (multi-class, one-vs-rest).
    Uses the best DL model for detailed per-class ROC.
    """
    print("\n[PLOT] DL ROC Curves (One-vs-Rest)...")

    if class_names is None:
        class_names = IMAGE_CLASSES

    # Find best DL model
    best_name = max(dl_results, key=lambda k: dl_results[k]['val_accuracy'])
    res = dl_results[best_name]

    y_true = res['true_labels']
    y_score = res['pred_proba']

    # Binarize labels
    y_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = sns.color_palette("husl", n_classes)

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                label=f'{class_names[i]} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curves - {best_name} (One-vs-Rest)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        path = os.path.join(RESULTS_DIR, "roc_curves_dl.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# 5. EXPERIMENT MATRIX HEATMAP
# ═══════════════════════════════════════════════════════════════════

def plot_experiment_heatmap(experiment_df, save=True):
    """
    Plot a heatmap of the experiment matrix (DL × ML combined scores).
    """
    print("\n[PLOT] Experiment Matrix Heatmap...")

    # Pivot for heatmap
    pivot_df = experiment_df.pivot_table(
        index='DL Model',
        columns='ML Model',
        values='Combined Score',
        aggfunc='mean'
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(pivot_df, annot=True, fmt='.4f', cmap='YlOrRd',
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Combined Score'})
    ax.set_title('Experiment Matrix: DL × ML Combined Score',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('ML Model', fontsize=12)
    ax.set_ylabel('DL Model', fontsize=12)
    plt.xticks(rotation=30, ha='right')

    plt.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "experiment_heatmap.png")
        plt.savefig(path, dpi=DPI, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# MASTER EVALUATION FUNCTION
# ═══════════════════════════════════════════════════════════════════

def run_all_evaluations(dl_results, ml_results, y_test_ml, experiment_df):
    """
    Run all evaluation plots and save to results directory.
    """
    print("\n" + "="*60)
    print("  GENERATING ALL EVALUATION PLOTS")
    print("="*60)

    # 1. Accuracy Comparison
    plot_accuracy_comparison(dl_results, ml_results)

    # 2. Training Curves
    plot_training_curves(dl_results)

    # 3. Confusion Matrices
    plot_confusion_matrices_dl(dl_results)
    plot_confusion_matrices_ml(ml_results)

    # 4. ROC Curves
    plot_roc_curves_ml(ml_results, y_test_ml)
    plot_roc_curves_dl(dl_results)

    # 5. Experiment Heatmap
    plot_experiment_heatmap(experiment_df)

    print("\n  ✓ All plots saved to:", RESULTS_DIR)
    print(f"  Total plots generated: 7")
