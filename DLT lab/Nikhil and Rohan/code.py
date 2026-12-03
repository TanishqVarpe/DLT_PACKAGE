# Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Load dataset
data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Select important features
X = data[['MonthlyIncome', 'TotalWorkingYears',
          'JobSatisfaction', 'OverTime']].copy()

# Convert OverTime into numeric values
X['OverTime'] = X['OverTime'].map({
    'Yes': 1,
    'No': 0
})

# Target variable
y = data['Attrition'].map({
    'Yes': 1,
    'No': 0
})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create ANN model
model = Sequential()

# Input layer and hidden layers
model.add(Dense(16, activation='relu',
                input_shape=(X_train.shape[1],)))

model.add(Dense(12, activation='relu'))

model.add(Dense(8, activation='relu'))

# Output layer
model.add(Dense(1, activation='sigmoid'))

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Predict employee attrition
predictions = model.predict(X_test)

print("\nEmployee Attrition Predictions:")

for i in range(5):
    if predictions[i][0] >= 0.5:
        print("Employee", i+1, ": Will Leave")
    else:
        print("Employee", i+1, ": Will Stay")