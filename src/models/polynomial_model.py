import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import generate_training_data
from model_training import my_train_val_test_split
from model_stats import model_stats
from submission_generation import generate_submission

# Data and model
train_data = pd.read_csv("./data/X_train.csv")

model_path = "./models/linearRegression2.joblib"

X, y = generate_training_data(train_data)

model = Pipeline(
    [
        (
            "poly",
            PolynomialFeatures(degree=4),
        ),  # Warning: running a high degree requires an equally high end hardware machine
        ("model", MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
    ]
)

# Splitting
X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y, train_size=0.8, val_size=0.2)

# Training
model.fit(X_train, Y_train)

# Predicting
Y_pred = model.predict(X_val)

# Stats (graphical and numerical)
model_stats(X_val, Y_val, Y_pred)

# Submission Generation
generate_submission(model)
