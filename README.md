# ChronoTrend AI – LSTM-Based Financial Time Series Forecasting System

## Project Overview
ChronoTrend AI predicts stock price trends using LSTM deep learning models. The project downloads historical stock data, trains an LSTM model, and visualizes predicted vs actual stock prices. A Streamlit app provides an interactive interface for exploring stock trends.

## Features
- Predict stock prices using LSTM
- Compare predictions vs actual data
- Save model, graph, and RMSE metrics
- Interactive Streamlit dashboard
- Professional folder structure for modular code

## Folder Structure
- `data/` → raw and processed datasets
- `notebooks/` → EDA & experimentation
- `src/` → main scripts: training, prediction, preprocessing
- `models/` → trained LSTM model
- `outputs/` → graphs & evaluation metrics
- `app/` → Streamlit interactive app

## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt
