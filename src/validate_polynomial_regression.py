from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

from data_preprocessing import register_all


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
    
    return best_model, best_rmse


best_model, best_rmse = validate_poly_regression(X_train, Y_train, X_test, Y_test, degrees=range(1, 4))

