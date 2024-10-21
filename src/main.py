import joblib
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from data_processing.data_preprocessing import feature_engineering_analysis, generate_training_data
from data_processing.data_visualization import visualize_dataset
from model_stats import model_stats
from model_training import my_train_val_test_split
from data_processing.submission_generation import generate_submission


def general_main():
    # Import .csv
    train_data = pd.read_csv("./data/X_train.csv")

    # Data Visualization
    visualize_dataset(train_data, n_sims=3)

    # Variable Analysis
    feature_engineering_analysis(train_data)

    # Preprocessing
    X, y = generate_training_data(train_data)

    # Pipeline Definition
    model = Pipeline(
        [
            ("scaler", StandardScaler()),  # Feature scaling
            ("poly", PolynomialFeatures(degree=2)),  # Adds polynomial combinations of features
            ("model", MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
        ]
    )

    # Splitting
    X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y)

    # Train
    model.fit(X_train, Y_train)

    # Predict
    Y_pred = model.predict(X_val)

    # Stats (graphical and numerical)
    model_stats(X_val, Y_val, Y_pred, n_pred=3)

    # Generate Submission
    generate_submission(model)


def distance_kernel(distances):
    # 0.000...01 to try to prevent dividing by 0
    return 1 / np.square(distances + 0.0000001)


def knn_main():

    # Import .csv
    train_data = pd.read_csv("./data/X_train.csv")

    # Preprocessing
    X, y = generate_training_data(train_data)

    param_grid = {
        "knn__n_neighbors": [x for x in range(1, 25)],
        "knn__weights": ["distance", distance_kernel],
    }

    # Pipeline Definition
    model = Pipeline(
        [
            ("knn", KNeighborsRegressor()),
        ]
    )

    # Splitting
    X_train, Y_train, X_val, Y_val, _, _ = my_train_val_test_split(X, y, train_size=0.8, val_size=0.2)

    grid_search = GridSearchCV(model, param_grid, cv=5, scoring="neg_root_mean_squared_error")
    grid_search.fit(X_train, Y_train)

    # Print the best parameters and best score
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {-grid_search.best_score_}")

    # Use the best model from the grid search for predictions
    best_model = grid_search.best_estimator_
    Y_pred = best_model.predict(X_val)

    joblib.dump(best_model, "./models/best_knn.joblib")

    # Stats (graphical and numerical)
    model_stats(X_val, Y_val, Y_pred)

    # Generate Submission
    generate_submission(model)


if __name__ == "__main__":
    general_main()
    # knn_main()
