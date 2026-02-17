import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
from io import BytesIO

# Page config
st.set_page_config(page_title="ChronoTrend AI", layout="wide")
st.title("ChronoTrend AI - Stock Price Forecasting")
st.write("Predict stock prices using LSTM Deep Learning")

# Dropdown of multiple companies
companies = {
    "Infosys": "INFY.NS",
    "TCS": "TCS.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC Bank": "HDFCBANK.NS"
}

company_name = st.selectbox("Select Company", list(companies.keys()))
ticker = companies[company_name]

start_date = st.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2023-01-01"))

if st.button("Predict Stock Prices"):
    # Download data
    data = yf.download(ticker, start=start_date, end=end_date)
    st.subheader("Historical Data (Last 10 Rows)")
    st.dataframe(data.tail(10))

    close_data = data[['Close']]

    # Normalize
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_data)

    # Prepare test data
    train_len = int(len(scaled_data)*0.8)
    test_data = scaled_data[train_len-60:]
    x_test = []
    y_test = scaled_data[train_len:, 0]

    for i in range(60, len(test_data)):
        x_test.append(test_data[i-60:i, 0])

    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    # Load model
    model = load_model("../models/lstm_model.h5")

    # Predict
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions.reshape(-1,1))
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1))

    # Compute RMSE
    from sklearn.metrics import mean_squared_error
    rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
    st.subheader(f"Model RMSE: {rmse:.2f}")

    # Plot
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(y_test_actual, color='blue', label='Actual Price')
    ax.plot(predictions, color='red', label='Predicted Price')
    ax.set_title(f'{company_name} Stock Price Prediction')
    ax.set_xlabel('Time')
    ax.set_ylabel('Price')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # Download button for graph
    buf = BytesIO()
    fig.savefig(buf, format="png")
    st.download_button(
        label="Download Prediction Graph",
        data=buf,
        file_name=f"{company_name}_prediction.png",
        mime="image/png"
    )
