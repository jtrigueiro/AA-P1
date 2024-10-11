import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

from data_preprocessing import generate_training_data, register_all

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import RidgeCV


def validate_poly_regression(X_train, y_train, X_val, y_val, regressor, degrees, max_features):
    # If there is no regressor, use Linear Regression
    if regressor is None:
        regressor = LinearRegression()

    best_degree = 0
    best_rmse = np.inf
    degree_list = []
    rmse_list = []

    # Test the model for each degree
    for i in degrees:
        # Train the model
        pipeline = Pipeline(
            [("poly", PolynomialFeatures(degree=i)), ("model", MultiOutputRegressor(regressor, n_jobs=-1))]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)

        # Get the number of features
        n_features = pipeline.named_steps["poly"].n_output_features_

        # Save the best degree run
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        degree_list.append(i)
        rmse_list.append(rmse)
        if rmse < best_rmse:
            best_rmse = rmse
            best_degree = i

        # Print the results for the current degree
        print(f"Degree: {i}, Number of Features: {n_features}, RMSE: {rmse}")

        # Stop if the number of features is higher than the max
        if max_features != None and n_features > max_features:
            break

    print(f"Best degree was: {best_degree} with RMSE: {best_rmse}")
    return best_degree, rmse, degree_list, rmse_list


# Test poly regression multiple times
def test_multiple_times(times, degree_range, regressor=None):
    # Load and split the data
    X, y = generate_training_data(pd.read_csv("./data/X_train.csv"))

    best_degrees = []
    best_rmses = []
    degree_lists = []  # List to hold all degree lists from each run
    rmse_lists = []  # List to hold all RMSE lists from each run

    # Test the poly regression multiple times
    for i in range(times):
        print(f"Running test {i+1} of {times}:")

        # Sample a random 1% of the data each time
        X_sample = X.sample(frac=0.01, random_state=100)
        y_sample = y.sample(frac=0.01, random_state=100)

        # Split the data
        X_train, X_test, Y_train, Y_test = train_test_split(X_sample, y_sample, test_size=0.2)

        # Check the best degree for each run
        best_degree, best_rmse, degree_list, rmse_list = validate_poly_regression(
            X_train, Y_train, X_test, Y_test, regressor, degree_range, None
        )
        # best_degree, best_rmse = validate_poly_regression(X_train, Y_train, X_test, Y_test, regressor, range(1, max_degree+1), None)

        # Save the best degree and RMSE for each run
        best_degrees.append(best_degree)
        best_rmses.append(best_rmse)

        # Append the lists for plotting later
        degree_lists.append(degree_list)
        rmse_lists.append(rmse_list)

    # Find the minimum RMSE
    max_rmse = min(best_rmses)
    max_index = best_rmses.index(max_rmse)
    print(f"The lowest RMSE value is: {max_rmse} at degree {best_degrees[max_index]}")

    run_comparisons = input("Show run comparisons? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        # Create subplots for all runs
        num_runs = len(degree_lists)  # Dynamic number of runs
        fig, axes = (
            plt.subplots(2, 2, figsize=(10, 8)) if num_runs <= 4 else plt.subplots(num_runs // 2, 2, figsize=(10, 8))
        )

        # Flatten the axes array for easier indexing
        axes = axes.flatten() if num_runs <= 4 else axes.flatten()

        # Loop through each run and plot on the respective subplot
        for i in range(num_runs):
            axes[i].plot(degree_lists[i], rmse_lists[i], marker="o", linestyle="-", label=f"Run {i+1}")
            axes[i].set_title(f"Run {i+1}")
            axes[i].set_xlabel("Degree")
            axes[i].set_ylabel("RMSE")
            axes[i].grid(True)

        # Adjust layout to avoid overlapping
        plt.tight_layout()
        plt.show()

    # Show comparison of all runs in a single graph
    run_comparisons_same_graph = input("Show run comparisons? (only 1 graph) (y/n): ").strip().lower()
    if run_comparisons_same_graph == "y" or run_comparisons_same_graph == "yes":

        # Additional plot for all runs in one graph
        plt.figure(figsize=(10, 6))
        for i in range(num_runs):
            plt.plot(
                degree_lists[i], rmse_lists[i], marker="o", linestyle="-", label=f"Run {i+1}"
            )  # Add the label for the legend

        plt.title("RMSE for All Runs")
        plt.xlabel("Degree")
        plt.ylabel("RMSE")
        plt.legend()
        plt.grid(True)
        plt.show()

    # Show a graphical distribution of the best degrees
    see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
    if see_distribution == "y" or see_distribution == "yes":
        plt.figure(figsize=(10, 6))
        sns.histplot(best_degrees, bins=max(degree_range), kde=False)
        plt.title("Degree distribution")
        plt.xlabel("Degree")
        plt.ylabel("Frequency")
        plt.show()


# number of times | max degree | use RidgeCV
test_multiple_times(10, range(1, 5), RidgeCV(alphas=[0.1, 1.0, 10.0]))
