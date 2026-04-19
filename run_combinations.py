import os
import time
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import copy

import sys
import codecs
sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from config import RESULTS_DIR
from preprocessing import preprocess_csv_full, preprocess_images_split
from dl_models import DL_MODEL_BUILDERS, train_dl_model
from ml_models import get_ml_models

def print_header(msg):
    print("\n" + "="*80)
    print(f"  {msg}")
    print("="*80)


def extract_dl_features(model, X_data):
    """
    Extract features from the penultimate layer of the DL model.
    If the model ends with a Dense(num_classes) layer, we take the output of the layer before it.
    """
    try:
        # Create a new model that outputs the activation of the penultimate layer
        feature_model = tf.keras.Model(
            inputs=model.input,
            outputs=model.layers[-2].output
        )
        features = feature_model.predict(X_data, verbose=0)
        
        # Flatten if necessary (though our layers[-2] is usually Dense or Dropout)
        if len(features.shape) > 2:
            features = features.reshape(features.shape[0], -1)
            
        return features
    except Exception as e:
        print(f"Warning: Extractor failed ({e}). Returning raw probabilities instead.")
        return model.predict(X_data, verbose=0)


def run_all_125_combinations():
    print_header("STARTING 125 COMBINATIONS PIPELINE")
    start_time = time.time()
    
    # 1. Define 5 Preprocessing Pipelines
    prep_pipelines = {
        "Prep_1_Base": {
            "csv": dict(scaler_type='standard', feature_method='none', handle_outliers=False),
            "img": dict(apply_histogram_eq=False, grayscale=False)
        },
        "Prep_2_CLAHE_KBest": {
            "csv": dict(scaler_type='standard', feature_method='selectkbest', handle_outliers=True),
            "img": dict(apply_histogram_eq=True, grayscale=False)
        },
        "Prep_3_MinMax_Gray": {
            "csv": dict(scaler_type='minmax', feature_method='none', handle_outliers=True),
            "img": dict(apply_histogram_eq=False, grayscale=True)
        },
        "Prep_4_PCA_BaseImg": {
            "csv": dict(scaler_type='standard', feature_method='pca', handle_outliers=True),
            "img": dict(apply_histogram_eq=False, grayscale=False)
        },
        "Prep_5_Full": {
            "csv": dict(scaler_type='standard', feature_method='selectkbest', handle_outliers=True),
            "img": dict(apply_histogram_eq=True, grayscale=False)
        }
    }

    # 2. DL Model Builders
    # imported DL_MODEL_BUILDERS from dl_models.py
    
    # 3. ML Models
    # imported get_ml_models() from ml_models.py
    
    results = []
    total_combinations = len(prep_pipelines) * len(DL_MODEL_BUILDERS) * 5
    current_iteration = 0

    # Execute main loops
    for prep_name, prep_kwargs in prep_pipelines.items():
        print_header(f"PREPROCESSING RUN: {prep_name}")
        
        # Process data
        X_tr_csv, X_ts_csv, y_tr_csv, y_ts_csv = preprocess_csv_full(**prep_kwargs["csv"])
        X_tr_img, X_ts_img, y_tr_img, y_ts_img, _ = preprocess_images_split(**prep_kwargs["img"])
        
        for dl_name, builder in DL_MODEL_BUILDERS.items():
            print(f"\n[{prep_name}] -> Training DL Model: {dl_name}")
            
            # Build and train DL model
            # Reusing X_tr_img and y_tr_img. We might need to split into train/val. 
            # In dl_models.py, train_dl_model expects X_train, y_train, X_val, y_val.
            dl_model = builder()
            try:
                dl_res = train_dl_model(dl_model, X_tr_img, y_tr_img, X_ts_img, y_ts_img)
            except Exception as e:
                print(f"Skipping DL training due to error: {e}")
                continue
                
            # Extract image features
            print(f"  Extracting features from {dl_name}...")
            img_features_train = extract_dl_features(dl_res['model'], X_tr_img)
            img_features_test = extract_dl_features(dl_res['model'], X_ts_img)
            
            # Combine image + table data
            # Use smaller length to simulate joined multimodal dataset
            n_train = min(len(img_features_train), len(X_tr_csv))
            n_test = min(len(img_features_test), len(X_ts_csv))
            
            X_train_fused = np.hstack([img_features_train[:n_train], X_tr_csv[:n_train]])
            X_test_fused = np.hstack([img_features_test[:n_test], X_ts_csv[:n_test]])
            y_train_fused = y_tr_csv[:n_train] # Target: Stroke Prediction
            y_test_fused = y_ts_csv[:n_test]   # Target: Stroke Prediction
            
            # Get fresh independent ML models
            ml_models_dict = get_ml_models()
            
            for ml_name, ml_config in ml_models_dict.items():
                current_iteration += 1
                progress = f"[{current_iteration}/{total_combinations}]"
                print(f"  {progress} Training ML Fusion: {ml_name}")
                
                ml_model = ml_config['model']
                
                try:
                    # Train ML natively or using GridSearchCV logic.
                    # To save immense time, we will run single fit instead of heavy grid search for 125 runs
                    # We just use the default hyperparameters provided in config['model']
                    ml_model.fit(X_train_fused, y_train_fused)
                    
                    y_pred = ml_model.predict(X_test_fused)
                    
                    acc = accuracy_score(y_test_fused, y_pred)
                    cm = confusion_matrix(y_test_fused, y_pred)
                    pres = precision_score(y_test_fused, y_pred, zero_division=0)
                    rec = recall_score(y_test_fused, y_pred, zero_division=0)
                    
                    if cm.shape == (2, 2):
                        TN, FP, FN, TP = cm.ravel()
                    else:
                        TN, FP, FN, TP = 0, 0, 0, 0  # Fallback if classes are degenerate
                        
                    results.append({
                        "Preprocessing": prep_name,
                        "DL_Model": dl_name,
                        "ML_Fusion_Model": ml_name,
                        "Accuracy": round(acc, 4),
                        "Recall": round(rec, 4),
                        "Precision": round(pres, 4),
                        "TP": TP,
                        "TN": TN,
                        "FP": FP,
                        "FN": FN
                    })
                    print(f"      -> Acc: {acc:.4f} | TP: {TP} TN: {TN} FP: {FP} FN: {FN}")
                    
                except Exception as e:
                    print(f"      -> ML failed: {e}")
                    results.append({
                        "Preprocessing": prep_name,
                        "DL_Model": dl_name,
                        "ML_Fusion_Model": ml_name,
                        "Accuracy": 0, "Recall": 0, "Precision": 0,
                        "TP": 0, "TN": 0, "FP": 0, "FN": 0
                    })
                    
    # Save the huge table
    df_results = pd.DataFrame(results)
    
    # Sort by Accuracy
    df_results = df_results.sort_values(by="Accuracy", ascending=False)
    
    csv_path = os.path.join(RESULTS_DIR, "125_combinations_results.csv")
    df_results.to_csv(csv_path, index=False)
    
    print_header("EXECUTION COMPLETE")
    print(f"Total time taken: {time.time() - start_time:.2f} seconds")
    print(f"Results saved to: {csv_path}")
    
    print("\nTop 5 Combinations:")
    print(df_results.head(5).to_string(index=False))

if __name__ == "__main__":
    run_all_125_combinations()
