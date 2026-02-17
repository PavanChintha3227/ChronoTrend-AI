import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import yfinance as yf
import os

# Ensure folders exist
os.makedirs("../outputs", exist_ok=True)

# Download latest stock data
data = yf.download("INFY.NS", start="2018-01-01", end="2023-01-01")
data = data[['Close']]

# Load the trained model
model = load_model("../models/lstm_model.h5")

# Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Create test dataset (last 20% for prediction)
train_len = int(len(scaled_data)*0.8)
test_data = scaled_data[train_len-60:]

x_test = []
y_test = scaled_data[train_len:, 0]

for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Predict
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions.reshape(-1,1))
y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1))

# Plot predictions
plt.figure(figsize=(12,6))
plt.plot(y_test_actual, color='blue', label='Actual Price')
plt.plot(predictions, color='red', label='Predicted Price')
plt.title('ChronoTrend AI - Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.legend()
plt.grid(True)
plt.savefig("../outputs/prediction_plot.png")  # Save plot
plt.show()

# Save evaluation metrics
from sklearn.metrics import mean_squared_error
rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
with open("../outputs/evaluation_metrics.txt", "w") as f:
    f.write(f"RMSE: {rmse}\n")

print(f"Prediction complete! RMSE: {rmse}")
print("Plot saved in outputs/prediction_plot.png")
