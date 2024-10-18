from matplotlib import pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from data_preprocessing import feature_engineering_analysis, generate_training_data
from data_visualization import visualize_dataset
from model_stats import model_stats
from model_training import my_train_val_test_split, train_model
from submission_generation import generate_submission


def main():
    # Import .csv
    train_data = pd.read_csv("./data/X_train.csv")

    # Data Visualization
    # visualize_dataset(train_data)

    # Variable Analysis
    # feature_engineering_analysis(train_data)

    # Preprocessing
    X, y = generate_training_data(train_data)

    # Pipeline Definition
    model = Pipeline(
        [
            ("scaler", None),  # Feature scaling
            ("poly", PolynomialFeatures(degree=3)),  # Adds polynomial combinations of features
            ("model", MultiOutputRegressor(RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0]), n_jobs=-1)),
        ]
    )

    # Splitting
    X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y)

    # Training
    Y_pred = train_model(model, X_train, Y_train, X_val)

    # Stats (graphical and numerical)
    model_stats(X_val, Y_val, Y_pred)

    # Generate Submission
    generate_submission(model)


if __name__ == "__main__":
    main()
