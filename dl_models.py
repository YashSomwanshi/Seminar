"""
dl_models.py - Deep Learning Models Module
============================================
Implements 5 deep learning models for Brain MRI classification (4 classes).

Models:
  1. Simple CNN
  2. CNN with BatchNorm + Dropout
  3. MobileNetV2 Transfer Learning
  4. ResNet50 Transfer Learning
  5. Custom Deep CNN
"""

import numpy as np
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from config import (
    IMG_SHAPE, NUM_IMAGE_CLASSES, DL_EPOCHS,
    EARLY_STOP_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR,
    RANDOM_SEED
)
import tensorflow as tf

tf.random.set_seed(RANDOM_SEED)


def get_callbacks():
    """Standard callbacks for all DL models."""
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1
        )
    ]


# ═══════════════════════════════════════════════════════════════════
# MODEL 1: Simple CNN
# ═══════════════════════════════════════════════════════════════════

def build_simple_cnn():
    """
    Simple CNN with 3 Conv2D blocks + MaxPooling + Dense layers.
    """
    model = models.Sequential(name="Simple_CNN")

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=IMG_SHAPE))
    model.add(layers.MaxPooling2D((2, 2)))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # Classifier
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dense(NUM_IMAGE_CLASSES, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ═══════════════════════════════════════════════════════════════════
# MODEL 2: CNN with BatchNorm + Dropout
# ═══════════════════════════════════════════════════════════════════

def build_batchnorm_cnn():
    """
    CNN with BatchNormalization and Dropout for regularization.
    4 Conv2D blocks with increasing filters.
    """
    model = models.Sequential(name="CNN_BatchNorm_Dropout")

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding='same', input_shape=IMG_SHAPE))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    # Block 4
    model.add(layers.Conv2D(256, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    # Classifier
    model.add(layers.Flatten())
    model.add(layers.Dense(512))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(NUM_IMAGE_CLASSES, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ═══════════════════════════════════════════════════════════════════
# MODEL 3: MobileNetV2 Transfer Learning
# ═══════════════════════════════════════════════════════════════════

def build_mobilenetv2():
    """
    Transfer Learning using MobileNetV2 pre-trained on ImageNet.
    Base layers frozen, custom classifier on top.
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=IMG_SHAPE
    )
    base_model.trainable = False  # Freeze base layers

    model = models.Sequential(name="MobileNetV2_Transfer")
    model.add(base_model)
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(NUM_IMAGE_CLASSES, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ═══════════════════════════════════════════════════════════════════
# MODEL 4: ResNet50 Transfer Learning
# ═══════════════════════════════════════════════════════════════════

def build_resnet50():
    """
    Transfer Learning using ResNet50 pre-trained on ImageNet.
    Base layers frozen, custom classifier on top.
    """
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=IMG_SHAPE
    )
    base_model.trainable = False  # Freeze base layers

    model = models.Sequential(name="ResNet50_Transfer")
    model.add(base_model)
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(NUM_IMAGE_CLASSES, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ═══════════════════════════════════════════════════════════════════
# MODEL 5: Custom Deep CNN
# ═══════════════════════════════════════════════════════════════════

def build_custom_deep_cnn():
    """
    Custom deeper CNN with 5 convolutional blocks and skip-connection-like structure.
    Uses GlobalAveragePooling instead of Flatten for parameter efficiency.
    """
    inputs = layers.Input(shape=IMG_SHAPE)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    # Block 5
    x = layers.Conv2D(512, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_IMAGE_CLASSES, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs, name="Custom_Deep_CNN")
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ═══════════════════════════════════════════════════════════════════
# MODEL REGISTRY & TRAINING
# ═══════════════════════════════════════════════════════════════════

DL_MODEL_BUILDERS = {
    "Simple CNN": build_simple_cnn,
    "CNN + BatchNorm + Dropout": build_batchnorm_cnn,
    "MobileNetV2 Transfer": build_mobilenetv2,
    "ResNet50 Transfer": build_resnet50,
    "Custom Deep CNN": build_custom_deep_cnn,
}


def train_dl_model(model, X_train, y_train, X_val, y_val, epochs=None):
    """
    Train a deep learning model with standard callbacks.
    Returns: history, test_loss, test_accuracy, predictions
    """
    if epochs is None:
        epochs = DL_EPOCHS

    print(f"\n{'─'*50}")
    print(f"  Training: {model.name}")
    print(f"  Parameters: {model.count_params():,}")
    print(f"{'─'*50}")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=get_callbacks(),
        verbose=1
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(X_val, y_val, verbose=0)
    predictions = model.predict(X_val, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_val, axis=1)

    print(f"\n  ✓ {model.name} — Val Accuracy: {test_acc:.4f}, Val Loss: {test_loss:.4f}")

    return {
        'model_name': model.name,
        'model': model,
        'history': history,
        'val_loss': test_loss,
        'val_accuracy': test_acc,
        'predictions': pred_classes,
        'pred_proba': predictions,
        'true_labels': true_classes
    }


def train_all_dl_models(X_train, y_train, X_val, y_val):
    """
    Train all 5 DL models and return results dictionary.
    """
    print("\n" + "="*60)
    print("  TRAINING ALL DEEP LEARNING MODELS")
    print("="*60)

    results = {}
    for name, builder in DL_MODEL_BUILDERS.items():
        print(f"\n{'━'*60}")
        print(f"  Building: {name}")
        print(f"{'━'*60}")
        model = builder()
        model.summary()
        result = train_dl_model(model, X_train, y_train, X_val, y_val)
        results[name] = result

    # Summary table
    print("\n" + "="*60)
    print("  DL MODELS SUMMARY")
    print("="*60)
    print(f"  {'Model':<30} {'Accuracy':<12} {'Loss':<12}")
    print(f"  {'─'*54}")
    for name, res in results.items():
        print(f"  {name:<30} {res['val_accuracy']:<12.4f} {res['val_loss']:<12.4f}")

    return results


if __name__ == "__main__":
    # Quick test - build all models and print summaries
    for name, builder in DL_MODEL_BUILDERS.items():
        print(f"\n{'='*50}")
        print(f"  {name}")
        print(f"{'='*50}")
        model = builder()
        model.summary()
