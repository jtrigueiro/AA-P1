from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

from data_preprocessing import register_all

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import RidgeCV


def validate_poly_regression(X_train, y_train, X_val, y_val, regressor, degrees, max_features):
    # If there is no regressor, use Linear Regression
    if regressor is None:
        regressor = LinearRegression()

    best_degree = 0
    best_rmse = np.inf

    # Test the model for each degree
    for i in degrees:
        # Train the model
        pipeline = Pipeline([
            ("poly", PolynomialFeatures(degree=i)),
            ("model", MultiOutputRegressor(regressor, n_jobs=-1))
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)

        # Get the number of features
        n_features = pipeline.named_steps['poly'].n_output_features_
        
        # Save the best degree run
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        if rmse < best_rmse:
            best_rmse = rmse
            best_degree = i

        # Print the results for the current degree
        print(f"Degree: {i}, Number of Features: {n_features}, RMSE: {rmse}")

        # Stop if the number of features is higher than the max
        if max_features != None and n_features > max_features:
            break
    
    print(f"Best degree was: {best_degree} with RMSE: {best_rmse}")
    return best_degree, rmse
        
# Test poly regression multiple times 
def test_multiple_times(times, max_degree, regressor=None):
    # Load and split the data
    X, y = register_all()

    best_degrees = []
    best_rmses = []

    # Test the poly regression multiple times
    for i in range(times):
        print(f"Running test {i+1} of {times}:")

        # Sample a random 1% of the data each time
        X_sample = X.sample(frac=0.01, random_state=100)
        y_sample = y.sample(frac=0.01, random_state=100)

        # Split the data
        X_train, X_test, Y_train, Y_test = train_test_split(X_sample, y_sample, test_size=0.2)

        # Check the best degree for each run
        best_degree, best_rmse = validate_poly_regression(X_train, Y_train, X_test, Y_test, None, range(1, max_degree+1), None)
        #best_degree, best_rmse = validate_poly_regression(X_train, Y_train, X_test, Y_test, RidgeCV(alphas=[0.1, 1.0, 10.0]), range(1, max_degree+1), None)
        
        # Save the best degree and RMSE for each run
        best_degrees.append(best_degree)
        best_rmses.append(best_rmse)

    max_rmse = min(best_rmses)
    max_index = best_rmses.index(max_rmse)

    print(f"The lowest RMSE value is: {max_rmse} at degree {best_degrees[max_index]}")

    # Show a graphical the distribution of the best degrees
    see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
    if see_distribution == "y" or see_distribution == "yes":
        plt.figure(figsize=(10, 6))
        sns.histplot(best_degrees, bins=max_degree, kde=False)
        plt.title("Degree distribution")
        plt.xlabel("Degree")
        plt.ylabel("Frequency")
        plt.show()

# number of times | max degree | use RidgeCV
test_multiple_times(10, 3, RidgeCV(alphas=[0.1, 1.0, 10.0]))
