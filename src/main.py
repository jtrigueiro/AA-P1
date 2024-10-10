import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from data_preprocessing import generate_training_data
from data_visualization import visualize_dataset
from model_stats import model_stats
from model_training import train_model
from submission_generation import generate_submission


def main():
    # Import .csv
    train_data = pd.read_csv("./data/X_train.csv")

    # Data Visualization
    # visualize_dataset(train_data)

    # Preprocessing
    X, y = generate_training_data(train_data)

    # Pipeline Definition
    model = Pipeline(
        [
            # ("scaler", StandardScaler()),  # Feature scaling
            ("poly", PolynomialFeatures(degree=2)),  # Adds polynomial combinations of features
            ("model", MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
        ]
    )

    # Training
    X_test, Y_test, Y_pred = train_model(model, X, y)

    # Stats (graphical and numerical)
    model_stats(X_test, Y_test, Y_pred)

    # Generate Submission
    generate_submission(model)


if __name__ == "__main__":
    main()
