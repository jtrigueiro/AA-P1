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

# Load and split the data
X, y = register_all()
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=1, random_state=42)

def validate_poly_regression(X_train, y_train, X_val, y_val, regressor=None, degrees=range(1, 15), max_features=None):
    
    if regressor is None:
        regressor = LinearRegression()

    best_model = None
    best_rmse = np.inf
    best_degree = 0
    
    for degree in degrees:
        pipeline = Pipeline([
            ("poly", PolynomialFeatures(degree=degree)),
            ("model", MultiOutputRegressor(regressor, n_jobs=-1))
        ])
        
        X_train_sampled = X_train.sample(frac=0.01, random_state=42)
        y_train_sampled = y_train.loc[X_train_sampled.index]

        # In case checking sample size is needed
        # print(f"X_train {X_train_sampled.shape[0]} samples, {X_train_sampled.shape[1]} features")
        # print(f"Y_train {y_train_sampled.shape[0]} samples, {y_train_sampled.shape[1]} targets")
        
        pipeline.fit(X_train_sampled, y_train_sampled)
        
        y_pred = pipeline.predict(X_val)
        
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        
        n_features = pipeline.named_steps['poly'].n_output_features_
        print(f"Degree: {degree}, Number of Features: {n_features}, RMSE: {rmse}")
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = pipeline
            best_degree = degree
        
        if max_features and n_features > max_features:
            break
    
    print(f"Best degree: {best_degree} with RMSE: {best_rmse}")
    
    return best_degree, best_rmse

def multiple_tests(X_train, Y_train, X_test, Y_test, regressor=None, degrees=range(1, 15), runs=10):
    selected_degrees = []
    best_overall_degree = 0
    best_overall_rmse = 1000
    ss = ShuffleSplit(n_splits=runs, test_size=1, random_state=42) # to split dataset

    for i, (train_index, val_index) in enumerate(ss.split(X_train)):
        # new training and validation sets for each run
        X_train_split, X_val_split = X_train.iloc[train_index], X_train.iloc[val_index]
        Y_train_split, Y_val_split = Y_train.iloc[train_index], Y_train.iloc[val_index]
        
        best_degree, best_rmse = validate_poly_regression(X_train_split, Y_train_split, X_val_split, Y_val_split, regressor=regressor, degrees=degrees)
        selected_degrees.append(best_degree)
        print(f"Run {i+1}: Best Degree Selected = {best_degree}")

        # overall best degree and RMSE
        if best_rmse < best_overall_rmse:
            best_overall_rmse = best_rmse
            best_overall_degree = best_degree

    print(f"Overall Best Degree: {best_overall_degree} with RMSE: {best_overall_rmse}")

    see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
    if see_distribution == "y" or see_distribution == "yes":
        plt.figure(figsize=(10, 6))
        sns.histplot(selected_degrees, bins=len(degrees), kde=False)
        plt.title("Degree distribution")
        plt.xlabel("Degree")
        plt.ylabel("Frequency")
        plt.show()


# range(1, 10) if using high hardware specs
multiple_tests(X_train, Y_train, X_test, Y_test, regressor=RidgeCV(alphas=[0.1, 1.0, 10.0]), degrees=range(1, 5), runs=10)



# ------------- Cleaner Version 😉 -----------------

def validate_poly_regression_v2(X_train, y_train, X_val, y_val, regressor, degrees, max_features):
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
    return best_degree
        
# Test poly regression multiple times 
def test_multiple_times(times, max_degree):
    # Load and split the data
    X, y = register_all()

    best_degrees = []

    # Test the poly regression multiple times
    for i in range(times):
        print(f"Running test {i+1} of {times}:")

        # Sample a random 1% of the data each time
        X_sample = X.sample(frac=0.01, random_state=100)
        y_sample = y.sample(frac=0.01, random_state=100)

        # Split the data
        X_train, X_test, Y_train, Y_test = train_test_split(X_sample, y_sample, test_size=0.2)

        # Check the best degree for each run
        best_degree = validate_poly_regression_v2(X_train, Y_train, X_test, Y_test, None, range(1, max_degree+1), None)
        #best_degree = validate_poly_regression_v2(X_train, Y_train, X_test, Y_test, RidgeCV(alphas=[0.1, 1.0, 10.0]), range(1, max_degree+1), None)
        
        # Save the best degree for each run
        best_degrees.append(best_degree)

    # Show a graphical the distribution of the best degrees
    see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
    if see_distribution == "y" or see_distribution == "yes":
        plt.figure(figsize=(10, 6))
        sns.histplot(best_degrees, bins=max_degree, kde=False)
        plt.title("Degree distribution")
        plt.xlabel("Degree")
        plt.ylabel("Frequency")
        plt.show()

# number of times | max degree
#test_multiple_times(3, 4)