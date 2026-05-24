import numpy as np
from numpy import loadtxt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib   # MUST ADD THIS

# load dataset
dataset = loadtxt('diabetes.csv', delimiter=',', skiprows=1)

X = dataset[:, 0:8]
y = dataset[:, 8]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SAVE SCALER (IMPORTANT)
joblib.dump(scaler, "scaler.pkl")
print("Scaler saved successfully!")

# model
model = Sequential([
    Dense(12, activation='relu', input_shape=(8,)),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, epochs=150, batch_size=10)

# save model
model.save("model.h5")

print("Model saved successfully!")