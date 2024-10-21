import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import generate_training_data
from model_stats import model_stats
from model_training import my_train_val_test_split
from submission_generation import generate_submission

# Import .csv
train_data = pd.read_csv("./data/X_train.csv")

X, y = generate_training_data(train_data)
X_train, Y_train, X_val, Y_val, _, _ = my_train_val_test_split(X, y, train_size=0.8, val_size=0.2)

# Pipeline Definition
model = Pipeline(
    [
        ("knn", MultiOutputRegressor(KNeighborsRegressor(n_neighbors=6, n_jobs=-1))),
    ]
)

# Training
model.fit(X_train, Y_train)

# Predicting
Y_pred = model.predict(X_val)

# Stats (graphical and numerical)
model_stats(X_val, Y_val, Y_pred)

# Generate Submission
generate_submission(model)
