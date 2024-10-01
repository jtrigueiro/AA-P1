import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIM_SIZE = 257
closed = False
data = pd.read_csv("./data/X_train.csv")

# idx -> array with start of every simulation
idx = data[data.t == 10].index.values - (SIM_SIZE - 1)


def handle_close(event):
    global closed
    closed = True


def process_dataset(animate, save):
    if save:
        for k in range(idx.shape[0]):
            save_simulations(k)

    if animate:
        for k in range(idx.shape[0]):
            simulation_animation(k)


def simulation_animation(k):
    global closed
    pltidx = range(idx[k], idx[k] + SIM_SIZE)
    pltsquare = idx[k]

    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.mpl_connect("close_event", handle_close)

    fig.suptitle(f"Simulation {k}")

    (line1,) = ax.plot(data.x_1[pltidx], data.y_1[pltidx])
    (line2,) = ax.plot(data.x_2[pltidx], data.y_2[pltidx])
    (line3,) = ax.plot(data.x_3[pltidx], data.y_3[pltidx])

    (sqr1,) = ax.plot(data.x_1[pltsquare], data.y_1[pltsquare], "s")
    (sqr2,) = ax.plot(data.x_2[pltsquare], data.y_2[pltsquare], "o")
    (sqr3,) = ax.plot(data.x_3[pltsquare], data.y_3[pltsquare], "*")

    # Real-time update loop
    for i in range(SIM_SIZE):
        # Trajectory 1
        x1 = np.array(data.x_1[pltsquare : pltsquare + i + 1])
        y1 = np.array(data.y_1[pltsquare : pltsquare + i + 1])

        line1.set_xdata(x1)
        line1.set_ydata(y1)

        sqr1.set_xdata([x1[-1]])
        sqr1.set_ydata([y1[-1]])

        # Trajectory 2
        x2 = np.array(data.x_2[pltsquare : pltsquare + i + 1])
        y2 = np.array(data.y_2[pltsquare : pltsquare + i + 1])

        line2.set_xdata(x2)
        line2.set_ydata(y2)

        sqr2.set_xdata([x2[-1]])
        sqr2.set_ydata([y2[-1]])

        # Trajectory 3
        x3 = np.array(data.x_3[pltsquare : pltsquare + i + 1])
        y3 = np.array(data.y_3[pltsquare : pltsquare + i + 1])

        line3.set_xdata(x3)
        line3.set_ydata(y3)

        sqr3.set_xdata([x3[-1]])
        sqr3.set_ydata([y3[-1]])

        # Rescale
        ax.relim()
        ax.autoscale_view()

        plt.draw()
        plt.pause(0.05)

        if closed:
            closed = False
            break

    plt.ioff()
    plt.show()
    if closed:
        closed = False


def save_simulations(k):
    # If directory doesn't exist, create it.
    if not os.path.exists("./images"):
        os.makedirs("./images")

    pltidx = range(idx[k], idx[k] + SIM_SIZE)
    pltsquare = idx[k]

    plt.plot(data.x_1[pltidx], data.y_1[pltidx])
    plt.plot(data.x_2[pltidx], data.y_2[pltidx])
    plt.plot(data.x_3[pltidx], data.y_3[pltidx])
    plt.plot(data.x_1[pltsquare], data.y_1[pltsquare], "s")
    plt.plot(data.x_2[pltsquare], data.y_2[pltsquare], "s")
    plt.plot(data.x_3[pltsquare], data.y_3[pltsquare], "s")
    plt.xlabel(f"id={idx[k]}")

    name = "./images/" + str(k) + ".png"
    plt.savefig(name)
    plt.figure()


process_dataset(True, False)
