# Import libraries
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D,
    Flatten, Dense, Dropout
)

# Dataset path
dataset_path = "PlantVillage"

# Image parameters
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=42
)

# Load validation dataset
val_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=42
)

# Get number of classes
class_names = train_data.class_names
num_classes = len(class_names)

print("Number of Classes:", num_classes)
print("Disease Categories:", class_names)

# Normalize images
normalization = tf.keras.layers.Rescaling(1./255)

# Build CNN model
model = Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    normalization,

    # Convolution Layer 1
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Convolution Layer 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Convolution Layer 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Convolution Layer 4
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Flatten layer
    Flatten(),

    # Dense layer
    Dense(128, activation='relu'),

    # Output layer
    Dense(num_classes, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Train CNN model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Evaluate model
loss, accuracy = model.evaluate(val_data)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")

# Predict plant disease
for images, labels in val_data.take(1):

    predictions = model.predict(images)

    for i in range(5):

        predicted_class = tf.argmax(
            predictions[i]
        ).numpy()

        print(
            "Image", i+1,
            "Prediction:", class_names[predicted_class]
        )

# Plot accuracy
plt.plot(history.history['accuracy'],
         label='Training Accuracy')

plt.plot(history.history['val_accuracy'],
         label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('CNN Plant Disease Detection')
plt.legend()
plt.show()