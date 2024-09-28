# TODO: Model training logic goes here.

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from data_preprocessing import register_all

model_path = "./models/linearRegression2.joblib"

X, y = register_all()

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline(
    [
        # ("scaler", StandardScaler()),  # Feature scaling
        ("poly", PolynomialFeatures(degree=2)),  # Adds polynomial combinations of features
        ("model", MultiOutputRegressor(LinearRegression(), n_jobs=6)),
    ]
)

pipeline.fit(X_train, Y_train)

joblib.dump(pipeline, model_path)

Y_pred = pipeline.predict(X_test)

# Metrics for each label
r2 = r2_score(Y_test, Y_pred, multioutput="raw_values")
mse = mean_squared_error(Y_test, Y_pred, multioutput="raw_values")
mae = mean_absolute_error(Y_test, Y_pred, multioutput="raw_values")

# Print results
print(f"R^2 score per label: {r2}")
print(f"Mean Squared Error per label: {mse}")
print(f"Mean Absolute Error per label: {mae}")

# Metrics for all labels
r2_avg = r2_score(Y_test, Y_pred)
mse_avg = mean_squared_error(Y_test, Y_pred)
mae_avg = mean_absolute_error(Y_test, Y_pred)

print(f"\nAverage R^2 score: {r2_avg}")
print(f"Average Mean Squared Error: {mse_avg}")
print(f"Average Mean Absolute Error: {mae_avg}")


# Submission Generation
X_test_submission = pd.read_csv("./data/X_test.csv")
X_test_sub = X_test_submission.copy().drop("Id", axis=1)
submission = pd.DataFrame(pipeline.predict(X_test_sub))
submission.to_csv("./data/submission.csv")
