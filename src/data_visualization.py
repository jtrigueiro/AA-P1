import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIM_SIZE = 257
data = pd.read_csv("./data/X_train.csv")

# idx -> array with start of every simulation
idx = data[data.t == 10].index.values - (SIM_SIZE - 1)
print((idx.shape, data.t.min(), data.t.max()))
print(idx.shape[0])
print(idx)


# Displaying 100 random graphs from the dataset
# Careful when running with save = True!
def visualize_data(save):
    for k in range(idx.shape[0]):
        pltidx = range(idx[k], idx[k] + SIM_SIZE)
        pltsquare = idx[k]

        plt.plot(data.x_1[pltidx], data.y_1[pltidx])
        plt.plot(data.x_2[pltidx], data.y_2[pltidx])
        plt.plot(data.x_3[pltidx], data.y_3[pltidx])
        plt.plot(data.x_1[pltsquare], data.y_1[pltsquare], "s")
        plt.plot(data.x_2[pltsquare], data.y_2[pltsquare], "s")
        plt.plot(data.x_3[pltsquare], data.y_3[pltsquare], "s")
        plt.xlabel(f"id={idx[k]}")

        if save:
            name = "./images/" + str(k) + ".png"
            plt.savefig(name)
            continue

        plt.show()


def _register_simulation(X, y, simStart):
    endSim = simStart + SIM_SIZE - 1

    # print(f"simStart: {simStart}/ endSim: {endSim}")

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
    X = pd.DataFrame(columns=data.columns).drop("Id", axis=1)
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
