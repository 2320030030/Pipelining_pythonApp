import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
import os

MODEL_PATH = "trained_model.h5"

def train_model():
    df = pd.read_csv("data.csv")
    X = df[["Feature1", "Feature2"]].values.astype(float)
    y = df[["Output"]].values.astype(float)

    model = Sequential()
    model.add(Dense(32, input_dim=2, activation="linear"))
    model.add(Dense(16, activation="relu"))
    model.add(Dense(1, activation="linear"))

    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X, y, epochs=200, verbose=0)

    model.save(MODEL_PATH)
    print("✅ Model trained and saved.")
    return model

if __name__ == "__main__":
    train_model()
