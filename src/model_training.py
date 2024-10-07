import random
import joblib
import pandas as pd
import tqdm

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


def train_model(model, X, y, save=True):
    X_train, X_test, Y_train, Y_test = my_train_test_split(X, y)

    print("Training model...")
    model.fit(X_train, Y_train)

    if save:
        joblib.dump(model, model_path)

    Y_pred = model.predict(X_test)

    return X_test, Y_test, Y_pred
