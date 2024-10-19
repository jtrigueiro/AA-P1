import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_preprocessing import generate_training_data
from model_stats import model_stats
from model_training import my_train_val_test_split, train_model
from submission_generation import generate_submission

# Import .csv
train_data = pd.read_csv("./data/X_train.csv")

X, y = generate_training_data(train_data)

# Pipeline Definition
model = Pipeline([
    # ("scaler", StandardScaler()),  # Feature scaling
    ("knn", MultiOutputRegressor(KNeighborsRegressor(n_neighbors=19, n_jobs=-1, weights="distance", metric="manhattan"))),
])
# Training
X_test, Y_test, Y_pred = train_model(model, X, y)

# Stats (graphical and numerical)
model_stats(X_test, Y_test, Y_pred)

# Generate Submission
generate_submission(model)
