import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIM_SIZE = 257
data = pd.read_csv("./data/X_train.csv")

# idx -> array with start of every simulation
idx = data[data.t == 10].index.values - (SIM_SIZE - 1)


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


visualize_data(False)
