from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import time
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from data_processing.data_preprocessing import generate_training_data
from model_training import my_train_val_test_split
from data_processing.submission_generation import generate_submission

# Import .csv
train_data = pd.read_csv("./data/X_train.csv")

# Preprocessing
X, y = generate_training_data(train_data)


def upgraded_validate_knn_regression(
    X_train,
    y_train,
    X_val,
    y_val,
    cross_validation,
    k=range(1, 5),
    weights_options=["uniform", "distance"],
    metrics=["euclidean", "manhattan"],
):
    results = []
    best_rmse = float("inf")
    best_model = None
    best_k = float("inf")

    for neighbors in k:
        for scaling in [True, False]:
            for weights in weights_options:
                for metric in metrics:
                    if scaling:
                        knn_model = Pipeline(
                            [
                                ("scaler", StandardScaler()),  # Feature scaling
                                (
                                    "knn",
                                    MultiOutputRegressor(
                                        KNeighborsRegressor(
                                            n_neighbors=neighbors, n_jobs=-1, weights=weights, metric=metric
                                        )
                                    ),
                                ),
                            ]
                        )
                        scaling_label = "with_scaler"
                    else:
                        knn_model = Pipeline(
                            [
                                (
                                    "knn",
                                    MultiOutputRegressor(
                                        KNeighborsRegressor(
                                            n_neighbors=neighbors, n_jobs=-1, weights=weights, metric=metric
                                        )
                                    ),
                                ),
                            ]
                        )
                        scaling_label = "without_scaler"

                    # Training time
                    start_train = time.time()
                    knn_model.fit(X_train, y_train)
                    train_time = time.time() - start_train

                    # Inference time
                    start_inference = time.time()
                    y_pred = knn_model.predict(X_val)
                    inference_time = time.time() - start_inference

                    mae = mean_absolute_error(y_val, y_pred)
                    rmse = mean_squared_error(y_val, y_pred) ** 0.5  # RMSE

                    if cross_validation:
                        scores = cross_val_score(knn_model, X, y, cv=5, scoring="neg_mean_squared_error")
                        mse_scores = np.sqrt(-scores)
                        rmse = mse_scores.mean()

                    results.append(
                        {
                            "k": neighbors,
                            "scaling": scaling_label,
                            "weights": weights,
                            "metric": metric,
                            "RMSE": rmse,
                            "train_time": train_time,
                            "inference_time": inference_time,
                        }
                    )

                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model = knn_model

                    print(
                        f"k={neighbors} ({scaling_label}, weights={weights}, metric={metric}): RMSE={rmse:.4f}, Train Time={train_time:.4f}s, Inference Time={inference_time:.4f}s"
                    )

    return pd.DataFrame(results), best_model, best_rmse


def validate_knn_regression(X_train, y_train, X_val, y_val, cross_validation, k=range(1, 16)):
    results = []
    best_rmse = float("inf")
    best_model = None
    for neighbors in k:

        knn_model = Pipeline(
            [
                ("knn", MultiOutputRegressor(KNeighborsRegressor(n_neighbors=neighbors, n_jobs=-1))),
            ]
        )

        # Training time
        start_train = time.time()
        knn_model.fit(X_train, y_train)
        train_time = time.time() - start_train

        # Inference time
        start_inference = time.time()
        y_pred = knn_model.predict(X_val)
        inference_time = time.time() - start_inference

        rmse = mean_squared_error(y_val, y_pred) ** 0.5

        if cross_validation:
            scores = cross_val_score(knn_model, X, y, cv=5, scoring="neg_mean_squared_error")
            rmse = np.sqrt(-scores).mean()

        results.append({"k": neighbors, "RMSE": rmse, "train_time": train_time, "inference_time": inference_time})

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = knn_model
            best_k = neighbors

        print(f"k={neighbors}: RMSE={rmse:.4f}, Train Time={train_time:.4f}s, Inference Time={inference_time:.4f}s")

    return pd.DataFrame(results), best_model, best_rmse


upgraded_knn = input("Use upgraded validation function (tests ALL model combinations)? (y/n): ").strip().lower()

# Data splitting
X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y)

if upgraded_knn == "y" or upgraded_knn == "yes":
    knn_results, best_model, best_rmse = upgraded_validate_knn_regression(
        X_train, Y_train, X_val, Y_val, False, k=range(1, 2)
    )
else:
    knn_results, best_model, best_rmse = validate_knn_regression(X_train, Y_train, X_val, Y_val, False, k=range(1, 20))

print(knn_results)

# Display the model with the best overall RMSE
print(f"Best model: {best_model} with RMSE={best_rmse:.4f}")

# Plot 1: RMSE vs k
plt.figure(figsize=(10, 5))
plt.plot(knn_results["k"], knn_results["RMSE"], marker="o", color="b", label="RMSE")
plt.title("RMSE vs k")
plt.xlabel("k")
plt.ylabel("RMSE")
plt.grid(True)
plt.legend()
plt.show()

# Plot 2: Train Time & Inference Time vs k
plt.figure(figsize=(10, 5))
plt.plot(knn_results["k"], knn_results["train_time"], marker="o", color="g", label="Train Time")
plt.plot(knn_results["k"], knn_results["inference_time"], marker="o", color="r", label="Inference Time")
plt.title("Train Time & Inference Time vs k")
plt.xlabel("k")
plt.ylabel("Time (seconds)")
plt.grid(True)
plt.legend()
plt.show()

generate_submission(best_model)
