"""
preprocessing.py - Data Preprocessing Module
==============================================
Implements 5 preprocessing techniques each for CSV and Image data.

CSV Techniques:
  1. Missing value handling (median imputation)
  2. Outlier handling (IQR method)
  3. Label Encoding (binary/ordinal columns)
  4. One-Hot Encoding (multi-category columns)
  5. Feature scaling (StandardScaler) + Feature selection (SelectKBest)

Image Techniques:
  1. Resize to 224x224
  2. Normalize pixel values to [0,1]
  3. Data augmentation (rotation, flip, zoom, shift)
  4. Grayscale conversion comparison
  5. Histogram equalization (CLAHE)
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import (
    CSV_PATH, IMAGE_DIR, IMG_SIZE, BATCH_SIZE, RANDOM_SEED,
    TARGET_COL, DROP_COLS, NUMERICAL_COLS, BINARY_COLS,
    MULTICAT_COLS, IMAGE_CLASSES, VALIDATION_SPLIT, TEST_SPLIT,
    FEATURE_SELECT_K
)


# ═══════════════════════════════════════════════════════════════════
# CSV PREPROCESSING
# ═══════════════════════════════════════════════════════════════════

def load_csv_data():
    """Load the stroke prediction CSV dataset."""
    print("\n" + "="*60)
    print("  LOADING CSV DATA")
    print("="*60)
    df = pd.read_csv(CSV_PATH)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Target distribution:\n{df[TARGET_COL].value_counts()}")
    return df


def handle_missing_values(df):
    """
    Technique 1: Missing Value Handling
    - Replace 'N/A' strings with NaN
    - Impute BMI with median
    - Drop rows with 'Other' gender (only 1 row)
    """
    print("\n[PREPROCESS 1] Handling missing values...")
    df = df.copy()

    # Drop the 'id' column
    df = df.drop(columns=DROP_COLS, errors='ignore')

    # Replace 'N/A' string with NaN
    df['bmi'] = df['bmi'].replace('N/A', np.nan)
    df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')

    # Count missing before imputation
    missing_count = df['bmi'].isna().sum()
    print(f"  BMI missing values: {missing_count}")

    # Impute with median
    bmi_median = df['bmi'].median()
    df['bmi'] = df['bmi'].fillna(bmi_median)
    print(f"  BMI imputed with median: {bmi_median:.2f}")

    # Remove 'Other' gender (only 1 row typically)
    if 'Other' in df['gender'].values:
        df = df[df['gender'] != 'Other']
        print("  Removed rows with 'Other' gender")

    print(f"  Final shape after missing value handling: {df.shape}")
    return df


def handle_outliers_iqr(df, columns=None):
    """
    Technique 2: Outlier Handling using IQR method
    - Caps outliers at Q1 - 1.5*IQR and Q3 + 1.5*IQR
    """
    print("\n[PREPROCESS 2] Handling outliers (IQR method)...")
    df = df.copy()
    if columns is None:
        columns = NUMERICAL_COLS

    for col in columns:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers_before = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  {col}: {outliers_before} outliers capped to [{lower:.2f}, {upper:.2f}]")

    return df


def encode_labels(df):
    """
    Technique 3: Label Encoding for binary/ordinal columns
    """
    print("\n[PREPROCESS 3] Label Encoding binary columns...")
    df = df.copy()
    label_encoders = {}

    for col in BINARY_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le
            print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    return df, label_encoders


def one_hot_encode(df):
    """
    Technique 4: One-Hot Encoding for multi-category columns
    """
    print("\n[PREPROCESS 4] One-Hot Encoding multi-category columns...")
    df = df.copy()

    for col in MULTICAT_COLS:
        if col in df.columns:
            unique_vals = df[col].nunique()
            print(f"  {col}: {unique_vals} unique values -> {unique_vals} new columns")

    df = pd.get_dummies(df, columns=MULTICAT_COLS, drop_first=False)
    # Convert boolean columns to int
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)
    print(f"  Shape after encoding: {df.shape}")
    return df


def scale_and_select_features(X, y, scaler_type='standard', method='selectkbest', k=None):
    """
    Technique 5: Feature Scaling + Feature Selection
    - StandardScaler or MinMaxScaler
    - SelectKBest or PCA for dimensionality reduction
    """
    print("\n[PREPROCESS 5] Scaling & Feature Selection...")
    if k is None:
        k = min(FEATURE_SELECT_K, X.shape[1])

    # Scaling
    if scaler_type == 'standard':
        scaler = StandardScaler()
        print(f"  Using StandardScaler")
    else:
        scaler = MinMaxScaler()
        print(f"  Using MinMaxScaler")

    X_scaled = scaler.fit_transform(X)

    # Feature Selection
    if method == 'selectkbest':
        selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = selector.fit_transform(X_scaled, y)
        selected_mask = selector.get_support()
        selected_features = [X.columns[i] for i in range(len(selected_mask)) if selected_mask[i]]
        print(f"  SelectKBest (k={k}): {selected_features}")
    elif method == 'pca':
        selector = PCA(n_components=k, random_state=RANDOM_SEED)
        X_selected = selector.fit_transform(X_scaled)
        explained = sum(selector.explained_variance_ratio_) * 100
        print(f"  PCA (n={k}): {explained:.1f}% variance explained")
    else:
        X_selected = X_scaled
        selector = None
        print(f"  No feature selection applied")

    return X_selected, scaler, selector


def preprocess_csv_full(scaler_type='standard', feature_method='selectkbest',
                        handle_outliers=True):
    """
    Full CSV preprocessing pipeline.
    Returns X_train, X_test, y_train, y_test
    """
    print("\n" + "="*60)
    print(f"  CSV PREPROCESSING PIPELINE")
    print(f"  Scaler: {scaler_type} | Features: {feature_method} | Outliers: {handle_outliers}")
    print("="*60)

    # Load
    df = load_csv_data()

    # 1. Missing values
    df = handle_missing_values(df)

    # 2. Outliers
    if handle_outliers:
        df = handle_outliers_iqr(df)

    # 3. Label encoding
    df, label_encoders = encode_labels(df)

    # 4. One-hot encoding
    df = one_hot_encode(df)

    # Separate features and target
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # 5. Scale and select
    X_processed, scaler, selector = scale_and_select_features(
        X, y, scaler_type=scaler_type, method=feature_method
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    print(f"\n  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Train target distribution: {np.bincount(y_train)}")
    print(f"  Test target distribution: {np.bincount(y_test)}")

    return X_train, X_test, y_train, y_test


# ═══════════════════════════════════════════════════════════════════
# IMAGE PREPROCESSING
# ═══════════════════════════════════════════════════════════════════

def apply_clahe(image):
    """
    Technique 5 (Image): Histogram Equalization using CLAHE
    Applied to the luminance channel of LAB color space.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced


def load_images_from_directory(apply_histogram_eq=False, grayscale=False):
    """
    Load all images from the image directory structure.

    Techniques applied:
      1. Resize to IMG_SIZE (224x224)
      2. Normalize to [0,1]
      4. Grayscale conversion (optional comparison)
      5. CLAHE histogram equalization (optional)

    Returns: images array, labels array, class_names
    """
    print("\n" + "="*60)
    print("  LOADING IMAGE DATA")
    print(f"  Histogram EQ: {apply_histogram_eq} | Grayscale: {grayscale}")
    print("="*60)

    images = []
    labels = []

    for class_idx, class_name in enumerate(IMAGE_CLASSES):
        class_dir = os.path.join(IMAGE_DIR, class_name)
        if not os.path.exists(class_dir):
            print(f"  WARNING: Directory not found: {class_dir}")
            continue

        class_files = [f for f in os.listdir(class_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif'))]
        print(f"  {class_name}: {len(class_files)} images found")

        for fname in class_files:
            fpath = os.path.join(class_dir, fname)
            try:
                # Read image
                img = cv2.imread(fpath)
                if img is None:
                    continue

                # Technique 1: Resize
                img = cv2.resize(img, IMG_SIZE)

                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Technique 5: CLAHE histogram equalization
                if apply_histogram_eq:
                    img = apply_clahe(img)

                # Technique 4: Grayscale comparison
                if grayscale:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    img = np.stack([img]*3, axis=-1)  # Keep 3 channels for model compatibility

                # Technique 2: Normalize to [0, 1]
                img = img.astype(np.float32) / 255.0

                images.append(img)
                labels.append(class_idx)
            except Exception as e:
                print(f"  Error loading {fpath}: {e}")
                continue

    images = np.array(images)
    labels = np.array(labels)
    print(f"\n  Total images loaded: {len(images)}")
    print(f"  Image array shape: {images.shape}")
    print(f"  Label distribution: {np.bincount(labels)}")

    return images, labels, IMAGE_CLASSES


def create_image_generators():
    """
    Technique 3: Data Augmentation using ImageDataGenerator
    Creates train generator (with augmentation) and validation generator (no augmentation).
    """
    print("\n[IMAGE PREPROCESS] Creating data augmentation generators...")

    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=VALIDATION_SPLIT
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        validation_split=VALIDATION_SPLIT
    )

    train_generator = train_datagen.flow_from_directory(
        IMAGE_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=RANDOM_SEED,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        IMAGE_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=RANDOM_SEED,
        shuffle=False
    )

    print(f"  Training samples: {train_generator.samples}")
    print(f"  Validation samples: {val_generator.samples}")
    print(f"  Class indices: {train_generator.class_indices}")

    return train_generator, val_generator


def preprocess_images_split(apply_histogram_eq=False, grayscale=False):
    """
    Load images and split into train/test sets.
    Returns: X_train, X_test, y_train, y_test (as numpy arrays)
    """
    images, labels, class_names = load_images_from_directory(
        apply_histogram_eq=apply_histogram_eq,
        grayscale=grayscale
    )

    # One-hot encode labels for DL models
    from tensorflow.keras.utils import to_categorical
    labels_onehot = to_categorical(labels, num_classes=len(class_names))

    X_train, X_test, y_train, y_test = train_test_split(
        images, labels_onehot,
        test_size=TEST_SPLIT,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    print(f"\n  Image Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, class_names


if __name__ == "__main__":
    # Quick test
    print("Testing CSV preprocessing...")
    X_train, X_test, y_train, y_test = preprocess_csv_full()
    print(f"\nCSV - X_train: {X_train.shape}, y_train: {y_train.shape}")

    print("\nTesting Image loading...")
    images, labels, classes = load_images_from_directory()
    print(f"Images: {images.shape}, Labels: {labels.shape}")
