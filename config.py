"""
config.py - Global Configuration for Multimodal Deep Learning System
=====================================================================
Centralizes all paths, seeds, hyperparameters, and constants.
"""

import os
import random
import numpy as np

# ─── Reproducibility ────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Set TF seed after importing (done in main.py to avoid slow import here)

# ─── Paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(".")
CSV_PATH = os.path.join(BASE_DIR, "healthcare-dataset-stroke-data.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "image_data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results directory if not exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Image Configuration ───────────────────────────────────────────
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
DL_EPOCHS = 3
IMAGE_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_IMAGE_CLASSES = len(IMAGE_CLASSES)

# ─── CSV Configuration ─────────────────────────────────────────────
TARGET_COL = "stroke"
DROP_COLS = ["id"]
NUMERICAL_COLS = ["age", "avg_glucose_level", "bmi"]
BINARY_COLS = ["gender", "ever_married", "Residence_type"]
MULTICAT_COLS = ["work_type", "smoking_status"]

# ─── ML Hyperparameters ────────────────────────────────────────────
CV_FOLDS = 5
SCORING_METRIC = "accuracy"
FEATURE_SELECT_K = 10

# ─── DL Training ───────────────────────────────────────────────────
EARLY_STOP_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.2

# ─── Model Names ───────────────────────────────────────────────────
DL_MODEL_NAMES = [
    "Simple CNN",
    "CNN + BatchNorm + Dropout",
    "MobileNetV2 Transfer",
    "ResNet50 Transfer",
    "Custom Deep CNN"
]

ML_MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "SVM",
    "KNN",
    "XGBoost"
]

print(f"[CONFIG] Base directory: {BASE_DIR}")
print(f"[CONFIG] Results will be saved to: {RESULTS_DIR}")
