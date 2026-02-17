# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import os

# Create folders if not exist
os.makedirs("../data", exist_ok=True)
os.makedirs("../models", exist_ok=True)
os.makedirs("../outputs", exist_ok=True)

# Download stock data
data = yf.download("INFY.NS", start="2018-01-01", end="2023-01-01")
data.to_csv("../data/raw_data.csv")  # Save raw data

# Keep only Close price
data = data[['Close']]

# Normalize data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)
np.save("../data/scaled_data.npy", scaled_data)  # Save processed data

# Prepare training data
training_data_len = int(len(scaled_data)*0.8)
train_data = scaled_data[0:training_data_len]

x_train = []
y_train = []

for i in range(60, len(train_data)):
    x_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Build LSTM model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# Train model
model.fit(x_train, y_train, batch_size=32, epochs=5)

# Save model
model.save("../models/lstm_model.h5")
print("Model training completed and saved!")
