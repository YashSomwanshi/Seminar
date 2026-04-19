"""
experiments.py - Experiment Matrix Module
==========================================
Creates a matrix of experiments combining preprocessing, DL models, and ML models.
Stores results in a DataFrame for analysis.
"""

import numpy as np
import pandas as pd
from config import RANDOM_SEED, RESULTS_DIR, DL_MODEL_NAMES, ML_MODEL_NAMES
import os


def create_experiment_matrix(dl_results, ml_results, fusion_results=None):
    """
    Create an experiment matrix combining results from all models.

    Parameters:
        dl_results: dict of DL model results
        ml_results: dict of ML model results
        fusion_results: dict of fusion results (optional)

    Returns:
        DataFrame with experiment results
    """
    print("\n" + "="*60)
    print("  CREATING EXPERIMENT MATRIX")
    print("="*60)

    rows = []

    # Cross-product of DL and ML models
    for dl_name, dl_res in dl_results.items():
        for ml_name, ml_res in ml_results.items():
            row = {
                'DL Model': dl_name,
                'ML Model': ml_name,
                'DL Accuracy': dl_res['val_accuracy'],
                'DL Loss': dl_res['val_loss'],
                'ML Accuracy': ml_res['accuracy'],
                'ML CV Score': ml_res['cv_score'],
                'ML ROC AUC': ml_res['roc_auc'],
                'Combined Score': (dl_res['val_accuracy'] + ml_res['accuracy']) / 2
            }

            # Add fusion accuracy if available
            if fusion_results:
                for fusion_name, fusion_res in fusion_results.items():
                    row[f'Fusion ({fusion_name})'] = fusion_res['accuracy']

            rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by combined score
    df = df.sort_values('Combined Score', ascending=False).reset_index(drop=True)

    print(f"\n  Experiment Matrix Shape: {df.shape}")
    print(f"\n{df.to_string()}")

    # Save to CSV
    output_path = os.path.join(RESULTS_DIR, "experiment_matrix.csv")
    df.to_csv(output_path, index=False)
    print(f"\n  Saved to: {output_path}")

    return df


def create_preprocessing_experiment_matrix(preprocessing_configs, dl_results_dict,
                                            ml_results_dict):
    """
    Create a comprehensive matrix varying preprocessing techniques too.

    Parameters:
        preprocessing_configs: list of (name, config_dict) tuples
        dl_results_dict: dict mapping preprocess_name -> dl_results
        ml_results_dict: dict mapping preprocess_name -> ml_results

    Returns:
        DataFrame with full experiment results
    """
    print("\n" + "="*60)
    print("  CREATING FULL PREPROCESSING × MODEL MATRIX")
    print("="*60)

    rows = []

    for preprocess_name in dl_results_dict.keys():
        dl_results = dl_results_dict.get(preprocess_name, {})
        ml_results = ml_results_dict.get(preprocess_name, {})

        for dl_name, dl_res in dl_results.items():
            for ml_name, ml_res in ml_results.items():
                rows.append({
                    'Preprocessing': preprocess_name,
                    'DL Model': dl_name,
                    'ML Model': ml_name,
                    'DL Accuracy': dl_res['val_accuracy'],
                    'ML Accuracy': ml_res['accuracy'],
                    'Combined Score': (dl_res['val_accuracy'] + ml_res['accuracy']) / 2
                })

    df = pd.DataFrame(rows)
    df = df.sort_values('Combined Score', ascending=False).reset_index(drop=True)

    # Save
    output_path = os.path.join(RESULTS_DIR, "full_experiment_matrix.csv")
    df.to_csv(output_path, index=False)
    print(f"\n  Full Matrix Shape: {df.shape}")
    print(f"  Saved to: {output_path}")

    return df


def identify_best_models(experiment_df, dl_results, ml_results, fusion_results=None):
    """
    Identify the best performing models across all categories.
    """
    print("\n" + "="*60)
    print("  ★ BEST MODEL SELECTION ★")
    print("="*60)

    results = {}

    # Best DL Model
    best_dl_name = max(dl_results, key=lambda k: dl_results[k]['val_accuracy'])
    best_dl = dl_results[best_dl_name]
    print(f"\n  🏆 Best DL Model: {best_dl_name}")
    print(f"     Accuracy: {best_dl['val_accuracy']:.4f}")
    print(f"     Loss: {best_dl['val_loss']:.4f}")
    results['best_dl'] = {'name': best_dl_name, 'accuracy': best_dl['val_accuracy']}

    # Best ML Model
    best_ml_name = max(ml_results, key=lambda k: ml_results[k]['accuracy'])
    best_ml = ml_results[best_ml_name]
    print(f"\n  🏆 Best ML Model: {best_ml_name}")
    print(f"     Accuracy: {best_ml['accuracy']:.4f}")
    print(f"     Best Params: {best_ml['best_params']}")
    print(f"     ROC AUC: {best_ml['roc_auc']:.4f}")
    results['best_ml'] = {'name': best_ml_name, 'accuracy': best_ml['accuracy']}

    # Best Fusion
    if fusion_results:
        best_fusion_name = max(fusion_results, key=lambda k: fusion_results[k]['accuracy'])
        best_fusion = fusion_results[best_fusion_name]
        print(f"\n  🏆 Best Fusion Technique: {best_fusion_name}")
        print(f"     Accuracy: {best_fusion['accuracy']:.4f}")
        results['best_fusion'] = {'name': best_fusion_name, 'accuracy': best_fusion['accuracy']}

    # Best Overall Combination
    if len(experiment_df) > 0:
        best_row = experiment_df.iloc[0]
        print(f"\n  🏆 Best Overall Combination:")
        print(f"     DL Model: {best_row['DL Model']}")
        print(f"     ML Model: {best_row['ML Model']}")
        print(f"     Combined Score: {best_row['Combined Score']:.4f}")
        results['best_combination'] = {
            'dl': best_row['DL Model'],
            'ml': best_row['ML Model'],
            'score': best_row['Combined Score']
        }

    return results
