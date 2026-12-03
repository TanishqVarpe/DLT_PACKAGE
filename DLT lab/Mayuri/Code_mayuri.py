import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, BatchNormalization,
    GlobalAveragePooling2D, Dense, Dropout, Input
)
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


# --- 1. Generate Synthetic 64x64 RGB Plant Leaf Dataset ---
CLASS_NAMES = ["Healthy", "Leaf Spot", "Powdery Mildew", "Leaf Rust"]
IMG_SIZE = 64
SAMPLES_PER_CLASS = 350

def create_leaf_image(class_id):
    """Creates a 64x64 RGB image of a plant leaf with class-specific disease patterns."""
    img = np.random.uniform(0.15, 0.25, (IMG_SIZE, IMG_SIZE, 3))  # Dark soil background
    y_grid, x_grid = np.ogrid[:IMG_SIZE, :IMG_SIZE]
    cx, cy = np.random.randint(28, 36), np.random.randint(28, 36)

    # Oval leaf mask
    leaf_mask = ((x_grid - cx) / 22.0)**2 + ((y_grid - cy) / 14.0)**2 <= 1.0
    leaf_color = [0.18, 0.62, 0.20]  # Base green leaf color
    for c in range(3):
        img[:, :, c][leaf_mask] = np.clip(leaf_color[c] + np.random.normal(0, 0.04), 0, 1)

    # Add disease-specific visual symptoms inside the leaf
    if class_id == 1:  # Leaf Spot: Dark brown circular lesions
        for _ in range(np.random.randint(6, 12)):
            sx = np.random.randint(cx - 15, cx + 15)
            sy = np.random.randint(cy - 9, cy + 9)
            spot = ((x_grid - sx)**2 + (y_grid - sy)**2 <= np.random.randint(2, 4)**2) & leaf_mask
            img[spot] = [0.28, 0.16, 0.08]

    elif class_id == 2:  # Powdery Mildew: White-gray powdery patches
        for _ in range(np.random.randint(4, 8)):
            sx = np.random.randint(cx - 14, cx + 14)
            sy = np.random.randint(cy - 8, cy + 8)
            patch = ((x_grid - sx)**2 + (y_grid - sy)**2 <= np.random.randint(4, 7)**2) & leaf_mask
            img[patch] = [0.85, 0.87, 0.84]

    elif class_id == 3:  # Leaf Rust: Orange-rust colored pustules
        for _ in range(np.random.randint(10, 18)):
            sx = np.random.randint(cx - 16, cx + 16)
            sy = np.random.randint(cy - 10, cy + 10)
            pustule = ((x_grid - sx)**2 + (y_grid - sy)**2 <= np.random.randint(1, 3)**2) & leaf_mask
            img[pustule] = [0.85, 0.42, 0.10]

    # Add mild camera sensor noise
    img = np.clip(img + np.random.normal(0, 0.03, img.shape), 0, 1)
    return img.astype("float32")

X, y = [], []
for class_id in range(len(CLASS_NAMES)):
    for _ in range(SAMPLES_PER_CLASS):
        X.append(create_leaf_image(class_id))
        y.append(class_id)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training images: {X_train.shape}, Testing images: {X_test.shape}")


# --- 2. Build Deep CNN with Four Convolution Layers ---
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    # Convolution Block 1
    Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 2
    Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 3
    Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolution Block 4
    Conv2D(256, kernel_size=(3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Classification Head
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.4),
    Dense(len(CLASS_NAMES), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --- 3. Train the Deep CNN ---
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=20,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)


# --- 4. Evaluate on Test Set ---
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


# --- 5. Simulate Automated Leaf Disease Diagnosis ---
print("=== Automated Plant Leaf Disease Diagnosis ===")
sample_indices = np.random.choice(len(X_test), size=5, replace=False)
for idx in sample_indices:
    img = X_test[idx:idx+1]
    probs = model.predict(img, verbose=0)[0]
    pred_label = CLASS_NAMES[np.argmax(probs)]
    actual_label = CLASS_NAMES[y_test[idx]]
    confidence = np.max(probs) * 100
    print(f"Actual: {actual_label:<15} | Diagnosis: {pred_label:<15} (Confidence: {confidence:.1f}%)")