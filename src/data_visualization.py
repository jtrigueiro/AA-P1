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

def register_simulation(x, y, simId):
    startSim = simId * 257
    endSim = startSim + 257
    initialLine = data.iloc[startSim]
    row_repeated = pd.DataFrame([initialLine] * 257, columns=data.columns)
    x = pd.concat([x, row_repeated], ignore_index=True)
    x.t[startSim:endSim] = data.t[startSim:endSim]
    print (x.head())

# x = desired timestamp ; initial position
# y = position at desired timestamp
# totalsims = 4,053
def register_all():
    x = pd.DataFrame(columns=data.columns)
    y = pd.DataFrame(columns=data.columns).drop(["t", "v_x_1", "v_y_1", "v_x_2", "v_y_2", "v_x_3", "v_y_3", "Id"], axis=1)
    for i in range(4053):
        register_simulation(x, y, i)
    
register_all()


    