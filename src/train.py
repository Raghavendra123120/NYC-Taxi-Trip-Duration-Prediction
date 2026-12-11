
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from preprocessing import add_features, clean_training_data


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "train.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


def calculate_metrics(actual, predicted):
    predicted = np.maximum(predicted, 0)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    rmsle = np.sqrt(
        mean_squared_error(
            np.log1p(actual),
            np.log1p(predicted)
        )
    )

    return {
        "MAE_seconds": round(float(mae), 3),
        "RMSE_seconds": round(float(rmse), 3),
        "R2": round(float(r2), 4),
        "RMSLE": round(float(rmsle), 4)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200000)
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Original rows: {len(df):,}")

    df = clean_training_data(df)
    print(f"Rows after cleaning: {len(df):,}")

    if args.rows > 0 and len(df) > args.rows:
        df = df.sample(n=args.rows, random_state=42)

    print(f"Rows used for training: {len(df):,}")

    X = add_features(df)
    y = np.log1p(df["trip_duration"].astype(float))

    # Stratify using 10 trip-duration quantile groups.
    bins = pd.qcut(
        df["trip_duration"],
        q=10,
        labels=False,
        duplicates="drop"
    )

    X_train, X_test, y_train, y_test, bins_train, bins_test = (
        train_test_split(
            X,
            y,
            bins,
            test_size=0.2,
            random_state=42,
            stratify=bins
        )
    )

    actual_test = np.expm1(y_test)

    models = {
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeRegressor(
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ))
        ]),

        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(
                alpha=1.0,
                solver="auto",
                max_iter=1000
            ))
        ])
    }

    # Three-fold stratified cross-validation.
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    cv_results = []
    final_results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"\nCross-validating {name}...")

        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X_train, bins_train), start=1
        ):
            fold_model = joblib.load(
                MODEL_DIR / "temporary_model.joblib"
            ) if False else None

            # Create a fresh model for every fold.
            if name == "Decision Tree":
                fold_model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", DecisionTreeRegressor(
                        max_depth=10,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=42
                    ))
                ])
            else:
                fold_model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", Ridge(
                        alpha=1.0,
                        solver="auto",
                        max_iter=1000
                    ))
                ])

            fold_model.fit(
                X_train.iloc[train_idx],
                y_train.iloc[train_idx]
            )

            predictions = np.expm1(
                fold_model.predict(X_train.iloc[val_idx])
            )

            actual = np.expm1(y_train.iloc[val_idx])
            metrics = calculate_metrics(actual, predictions)
            fold_scores.append(metrics)

            print(
                f"Fold {fold}: "
                f"R2 = {metrics['R2']:.4f}"
            )

        for metric in ["R2", "RMSE_seconds", "MAE_seconds"]:
            values = [score[metric] for score in fold_scores]

            cv_results.append({
                "model": name,
                "metric": metric,
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4)
            })

        # Train final model and evaluate on held-out test data.
        print(f"Training final {name}...")
        model.fit(X_train, y_train)

        predictions = np.expm1(model.predict(X_test))
        test_metrics = calculate_metrics(actual_test, predictions)

        final_results.append({
            "model": name,
            **test_metrics
        })

        fitted_models[name] = model

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, MODEL_DIR / f"{safe_name}.joblib")

        print("Test metrics:", test_metrics)

    # Save cross-validation and test results.
    pd.DataFrame(cv_results).to_csv(
        OUTPUT_DIR / "cross_validation_results.csv",
        index=False
    )

    results_df = pd.DataFrame(final_results)
    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    # Select best model using test RMSLE.
    best_name = results_df.sort_values("RMSLE").iloc[0]["model"]

    joblib.dump(
        {
            "model": fitted_models[best_name],
            "model_name": best_name
        },
        MODEL_DIR / "best_model.joblib"
    )

    # Save Decision Tree feature importance.
    tree_model = fitted_models["Decision Tree"].named_steps["model"]

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": tree_model.feature_importances_
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    with open(OUTPUT_DIR / "metrics.json", "w") as file:
        json.dump(final_results, file, indent=4)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nCROSS VALIDATION RESULTS")
    print(pd.DataFrame(cv_results).to_string(index=False))

    print(f"\nBest model: {best_name}")
    print("All results saved in outputs folder.")


if __name__ == "__main__":
    main()
