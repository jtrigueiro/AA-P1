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

X, y = generate_training_data()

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

# Submission Generation
print("Generating submission...")
X_test_submission = pd.read_csv("./data/X_test.csv")
X_test_sub = X_test_submission.copy().drop("Id", axis=1)
submission = pd.DataFrame(pipeline.predict(X_test_sub))
submission.to_csv("./data/submission.csv")

model_stats(X_test, Y_test, Y_pred)
