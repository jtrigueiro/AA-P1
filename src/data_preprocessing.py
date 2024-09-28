import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm.auto as tqdm

SIM_SIZE = 257
data = pd.read_csv("./data/X_train.csv")


def _register_simulation(X, y, simStart):
    endSim = simStart + SIM_SIZE - 1

    # Prepare Features
    rows_repeated = pd.DataFrame([data.iloc[simStart][X.columns]] * SIM_SIZE, columns=X.columns)
    rows_repeated["t"] = data.loc[simStart:endSim, "t"].values
    if X.empty:
        X = rows_repeated.copy()
    else:
        X = pd.concat([X, rows_repeated], ignore_index=True)

    # Prepare Labels
    label_rows = pd.DataFrame(data[simStart : endSim + 1], columns=y.columns)
    if y.empty:
        y = label_rows.copy()
    else:
        y = pd.concat([y, label_rows], ignore_index=True)

    return X, y


# x = desired timestamp ; initial position
# y = position at desired timestamp
def register_all():
    if os.path.exists("./data/X.csv") and os.path.exists("./data/y.csv"):
        print("Existing preprocessing found!")
        return pd.read_csv("./data/X.csv"), pd.read_csv("./data/y.csv")

    idx = data[data.t == 10].index.values - (SIM_SIZE - 1)

    X = pd.DataFrame(
        columns=[
            "t",
            "x_1",
            "y_1",
            "x_2",
            "y_2",
            "x_3",
            "y_3",
        ]
    )
    y = pd.DataFrame(
        columns=[
            "x_1",
            "y_1",
            "x_2",
            "y_2",
            "x_3",
            "y_3",
        ]
    )

    for i, simIdx in tqdm.tqdm(enumerate(idx), total=len(idx), desc="Registering Simulations", unit="sims"):
        X, y = _register_simulation(X, y, simIdx)

    print("Storing results...")
    X.to_csv("./data/X.csv", sep=",", index=False, header=True)
    y.to_csv("./data/y.csv", sep=",", index=False, header=True)
    print("Done!")

    return X, y
