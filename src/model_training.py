import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from data_preprocessing import generate_training_data
from model_stats import model_stats

model_path = "./models/linearRegression2.joblib"


def train_model(model, X, y, save=True):

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model.fit(X_train, Y_train)

    if save:
        joblib.dump(model, model_path)

    Y_pred = model.predict(X_test)

    return X_test, Y_test, Y_pred
