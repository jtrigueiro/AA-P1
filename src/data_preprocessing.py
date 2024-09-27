import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

    progress_report = [0, 0, 0]
    for i, simIdx in enumerate(idx):
        X, y = _register_simulation(X, y, simIdx)

        # Report Progress
        if i == len(idx) - 1:
            print("Progress: 100%")
        elif i > len(idx) * 0.75 and progress_report[2] == 0:
            progress_report[2] = 1
            print("Progress: 75%")
        elif i > len(idx) * 0.5 and progress_report[1] == 0:
            progress_report[1] = 1
            print("Progress: 50%")
        elif i > len(idx) * 0.25 and progress_report[0] == 0:
            progress_report[0] = 1
            print("Progress: 25%")

    return X, y


X, y = register_all()

print("Storing results...")
X.to_csv("./data/X.csv", sep=",", index=False, header=True)
y.to_csv("./data/y.csv", sep=",", index=False, header=True)
