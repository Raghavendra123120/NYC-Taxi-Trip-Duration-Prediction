# NYC Taxi Trip Duration Prediction

A Python machine-learning project that predicts taxi trip duration in seconds using:
- Decision Tree Regressor
- Ridge Regression

## 1. Dataset

Download `train.csv` from the Kaggle competition:

https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data

Place the downloaded file here:

`dataset/train.csv`

The training data includes about 1.46 million trips. The project uses `trip_duration` as its target. It intentionally does **not** use `dropoff_datetime` as an input because that value is only known after a trip finishes and would cause target leakage.

## 2. Setup (Windows PowerShell)

Open this project folder in VS Code, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Train both models

```powershell
python src/train.py
```

By default, training uses a random sample of up to 200,000 cleaned rows to keep memory use reasonable on an 8 GB RAM computer.

To use all cleaned rows (requires more memory and time):

```powershell
python src/train.py --rows 0
```

## 4. Predict a new trip

After training:

```powershell
python src/predict.py
```

Edit the `new_trip` values inside `src/predict.py` to test another pickup and drop-off.

## 5. Outputs

- `models/decision_tree.joblib`
- `models/ridge_regression.joblib`
- `models/best_model.joblib`
- `outputs/model_comparison.csv`
- `outputs/metrics.json`

The best model is selected using validation RMSLE. MAE, RMSE and R² are also reported.

## 6. Features

- Vendor ID and passenger count
- Pickup and drop-off coordinates
- Haversine distance in kilometres
- Pickup hour, day and month
- Weekend indicator
- Store-and-forward flag

## 7. Important notes

- This is a learning project, not a live traffic-aware navigation system.
- The supplied data is historical (2016); predictions may not reflect current NYC traffic.
- The reported metrics are produced only after running training on your downloaded dataset. Do not assume example accuracy values.
