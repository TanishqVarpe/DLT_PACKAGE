# Import libraries
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout
)
from tensorflow.keras.regularizers import l2

# Dataset paths
train_dir = "casting_data/casting_data/train"
test_dir = "casting_data/casting_data/test"

# Image parameters
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    class_names=['ok_front', 'def_front'],
    validation_split=0.2,
    subset='training',
    seed=42
)

# Load validation dataset
val_data = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    class_names=['ok_front', 'def_front'],
    validation_split=0.2,
    subset='validation',
    seed=42
)

# Load testing dataset
test_data = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    class_names=['ok_front', 'def_front']
)

# Normalize images
normalization = tf.keras.layers.Rescaling(1./255)

# Build CNN model
model = Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    normalization,

    Conv2D(32, (3, 3), activation='relu',
           kernel_regularizer=l2(0.001)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu',
           kernel_regularizer=l2(0.001)),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu',
           kernel_regularizer=l2(0.001)),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation='relu',
          kernel_regularizer=l2(0.001)),

    # Dropout layer
    Dropout(0.5),

    # Output layer
    Dense(1, activation='sigmoid')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Predict sample images
for images, labels in test_data.take(1):

    predictions = model.predict(images)

    for i in range(5):
        if predictions[i][0] >= 0.5:
            result = "Defective Product"
        else:
            result = "Non-Defective Product"

        print("Image", i+1, ":", result)

# Plot accuracy
plt.plot(history.history['accuracy'],
         label='Training Accuracy')

plt.plot(history.history['val_accuracy'],
         label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('CNN Model Accuracy')
plt.legend()
plt.show()