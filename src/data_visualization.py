import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

data = pd.read_csv("./data/X_train.csv")
# print(data.head())


# idx -> array with start of every simulation
idx = np.hstack((0, data[data.t == 10].index.values + 1))
print((idx.shape, data.t.min(), data.t.max()))
print(idx.shape [0])

# Displaying 100 random graphs from the dataset
# Careful when running with save = True!
def visualize_data(save):
    for k in range(idx.shape[0]):
        pltidx = range(idx [k],257+idx[k])
        pltsquare = idx[k]

        plt.plot(data.x_1[pltidx],data.y_1[pltidx])
        plt.plot(data.x_2[pltidx],data.y_2[pltidx])
        plt.plot(data.x_3[pltidx],data.y_3[pltidx])
        plt.plot(data.x_1[pltsquare], data.y_1[pltsquare], 's')
        plt.plot(data.x_2[pltsquare], data.y_2[pltsquare],'s')
        plt.plot(data.x_3[pltsquare], data.y_3[pltsquare], 's')

        if save:
            name = "./images/" + str(k) + ".png"
            plt.savefig(name)
            continue
        
        plt.show()


# visualize_data(True)