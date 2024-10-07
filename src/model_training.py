import random
import joblib
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
import tqdm
from data_preprocessing import generate_training_data
from model_stats import model_stats
from submission_generation import generate_submission

model_path = "./models/linearRegression2.joblib"


def my_train_test_split(X, y, test_size=0.2):
    SIM_SIZE = 257
    total_sims = int(len(X) / SIM_SIZE)

    X_train = pd.DataFrame(columns=X.columns)
    Y_train = pd.DataFrame(columns=y.columns)
    X_test = pd.DataFrame(columns=X.columns)
    Y_test = pd.DataFrame(columns=y.columns)

    for i in tqdm.tqdm(range(total_sims), total=total_sims, desc="Splitting training and test sets", unit="sims"):
        sim_idx = i * SIM_SIZE
        if random.random() < test_size:
            if X_test.empty:  # Assume that Y_test is empty as well
                X_test = X[sim_idx : sim_idx + SIM_SIZE].copy()
                Y_test = y[sim_idx : sim_idx + SIM_SIZE].copy()
            else:
                X_test = pd.concat([X_test, X[sim_idx : sim_idx + SIM_SIZE]], ignore_index=True)
                Y_test = pd.concat([Y_test, y[sim_idx : sim_idx + SIM_SIZE]], ignore_index=True)
        else:
            if X_train.empty:  # Assume that Y_train is empty as well
                X_train = X[sim_idx : sim_idx + SIM_SIZE].copy()
                Y_train = y[sim_idx : sim_idx + SIM_SIZE].copy()
            else:
                X_train = pd.concat([X_train, X[sim_idx : sim_idx + SIM_SIZE]], ignore_index=True)
                Y_train = pd.concat([Y_train, y[sim_idx : sim_idx + SIM_SIZE]], ignore_index=True)

    return X_train, X_test, Y_train, Y_test


X, y = generate_training_data()

X_train, X_test, Y_train, Y_test = my_train_test_split(X, y)

pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),  # Feature scaling
        ("poly", PolynomialFeatures(degree=2)),  # Adds polynomial combinations of features
        ("model", MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
    ]
)

pipeline.fit(X_train, Y_train)

joblib.dump(pipeline, model_path)

Y_pred = pipeline.predict(X_test)

# Submission Generation
generate_submission(pipeline)

model_stats(X_test, Y_test, Y_pred)
