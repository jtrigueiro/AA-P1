import random
import joblib
import numpy as np
import pandas as pd
import tqdm
from data_preprocessing import generate_training_data

model_path = "./models/linearRegression2.joblib"


def my_train_val_test_split(X, y, dataset_size=1.0, train_size=0.5, val_size=0.3):
    SIM_SIZE = 257
    total_sims = int((len(X) * dataset_size) / SIM_SIZE)

    print(f"Number of Simulations Considered: {total_sims}.")

    idxs = np.linspace(0, (total_sims - 1) * SIM_SIZE, total_sims)
    random.shuffle(idxs)

    X_train = pd.DataFrame(columns=X.columns)
    Y_train = pd.DataFrame(columns=y.columns)
    X_val = pd.DataFrame(columns=X.columns)
    Y_val = pd.DataFrame(columns=y.columns)
    Y_test = pd.DataFrame(columns=y.columns)
    Y_test = pd.DataFrame(columns=y.columns)

    for i in tqdm.tqdm(idxs, total=total_sims, desc="Splitting training and test sets", unit="sims"):
        X_sim = X[i : i + SIM_SIZE]
        Y_sim = y[i : i + SIM_SIZE]

        r = random.random()
        if r < train_size:
            if X_train.empty:  # Assume that Y_train is empty as well
                X_train = X_sim.copy()
                Y_train = Y_sim.copy()
            else:
                X_train = pd.concat([X_train, X_sim], ignore_index=True)
                Y_train = pd.concat([Y_train, Y_sim], ignore_index=True)
        elif r < train_size + val_size:
            if X_val.empty:  # Assume that Y_val is empty as well
                X_val = X_sim.copy()
                Y_val = Y_sim.copy()
            else:
                X_val = pd.concat([X_val, X_sim], ignore_index=True)
                Y_val = pd.concat([Y_val, Y_sim], ignore_index=True)
        else:
            if X_test.empty:  # Assume that Y_test is empty as well
                X_test = X_sim.copy()
                Y_test = Y_sim.copy()
            else:
                X_test = pd.concat([X_test, X_sim], ignore_index=True)
                Y_test = pd.concat([Y_test, Y_sim], ignore_index=True)

    return X_train, Y_train, X_val, Y_val, X_test, Y_test


X, y = generate_training_data()

X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y)


# pipeline = Pipeline(
#     [
#         ("scaler", StandardScaler()),  # Feature scaling
#         ("poly", PolynomialFeatures(degree=2)),  # Adds polynomial combinations of features
#         ("model", MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
#     ]
# )

# pipeline.fit(X_train, Y_train)

# joblib.dump(pipeline, model_path)

# Y_pred = pipeline.predict(X_test)

# # Submission Generation
# generate_submission(pipeline)

# model_stats(X_test, Y_test, Y_pred)
