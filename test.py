import numpy as np
from numpy import loadtxt
from keras.models import model_from_json

# load model
with open("model.json", "r") as json_file:
    model = model_from_json(json_file.read())

model.load_weights("model.h5")

# load data
dataset = loadtxt('diabetes.csv', delimiter=',', skiprows=1)
X = dataset[:, 0:8]
y = dataset[:, 8]

# predict
predictions = model.predict(X)

for i in range(5):
    print(f"{X[i]} => {int(predictions[i] > 0.5)} (Expected {int(y[i])})")