import os
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import tqdm.auto as tqdm
import seaborn as sns

SIM_SIZE = 257
data = None


def feature_engineering_analysis(dataset):
    dataset, _ = data_engineering_process(X_raw=dataset)

    sns.pairplot(dataset.copy().drop(["Id"], axis=1).sample(300), kind="hist")
    plt.show()

    corr = dataset.corr()
    sns.heatmap(corr, annot=True)
    plt.show()


def _register_simulation_raw(X, y, simStart):
    global data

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
def _register_all():
    global data

    idx = data[data.t == 10].index.values - (SIM_SIZE - 1)

    X = pd.DataFrame(columns=data.columns).drop(["Id"], axis=1)
    y = pd.DataFrame(columns=data.columns).drop(["t", "Id"], axis=1)

    for _, simIdx in tqdm.tqdm(enumerate(idx), total=len(idx), desc="Registering Simulations", unit="sims"):
        X, y = _register_simulation_raw(X, y, simIdx)

    return X, y


def data_engineering_process(X_raw=None, y_raw=None):
    X, y = X_raw, y_raw

    # Column drops/creation logic should be done here

    if X is not None:
        ## Drop velocities, not needed at the moment.
        X.drop(["v_x_1", "v_y_1", "v_x_2", "v_y_2", "v_x_3", "v_y_3"], axis=1, inplace=True)

        ## Distance between pairs of points
        # 1->2
        X["d_1_2"] = np.sqrt((X["x_1"] - X["x_2"]) ** 2 + (X["y_1"] - X["y_2"]) ** 2)
        # 1->3
        X["d_1_3"] = np.sqrt((X["x_1"] - X["x_3"]) ** 2 + (X["y_1"] - X["y_3"]) ** 2)
        # 3->2
        X["d_3_2"] = np.sqrt((X["x_3"] - X["x_2"]) ** 2 + (X["y_3"] - X["y_2"]) ** 2)

        ## Calculate center of mass of the system.
        # X["c_x"] = (X["x_1"] + X["x_2"] + X["x_3"]) / 3
        # X["c_y"] = (X["y_1"] + X["y_2"] + X["y_3"]) / 3

        # ## Distance of each body to the system's center of mass
        # # body 1
        # X["d_1_c"] = np.sqrt(X["x_1"] ** 2 + X["y_1"] ** 2)
        # # body 2
        # X["d_2_c"] = np.sqrt(X["x_2"] ** 2 + X["y_2"] ** 2)
        # # body 3
        # X["d_3_c"] = np.sqrt(X["x_3"] ** 2 + X["y_3"] ** 2)

        ## Drop third body. Has high correlation with other stuff
        # X.drop(["x_3", "y_3"], axis=1, inplace=True)
        pass

    if y is not None:
        ## Drop velocities, not needed at the moment.
        y.drop(["v_x_1", "v_y_1", "v_x_2", "v_y_2", "v_x_3", "v_y_3"], axis=1, inplace=True)

    return X, y


def generate_training_data(dataset):
    global data

    # If X and y .csv already exist, don't preprocess them again
    if os.path.exists("./data/X.csv") and os.path.exists("./data/y.csv"):
        print("Existing preprocessing found!")
        return pd.read_csv("./data/X.csv"), pd.read_csv("./data/y.csv")

    data = dataset

    X_raw, y_raw = _register_all()

    X, y = data_engineering_process(X_raw=X_raw, y_raw=y_raw)

    # Storing DFs to .csv files
    print("Storing results...")
    X.to_csv("./data/X.csv", sep=",", index=False, header=True)
    y.to_csv("./data/y.csv", sep=",", index=False, header=True)
    print("Done!")

    return X, y
