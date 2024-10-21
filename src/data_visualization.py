import os
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIM_SIZE = 257
closed = False
data = None
idx = None


def handle_close(event):
    global closed
    closed = True


def visualize_dataset(dataset, animate=True, save=False, rand=True, n_sims=None):
    global data
    global idx

    data = dataset

    ## Calculate center of mass of the system.
    data["c_x"] = (data["x_1"] + data["x_2"] + data["x_3"]) / 3
    data["c_y"] = (data["y_1"] + data["y_2"] + data["y_3"]) / 3

    # idx -> array with start of every simulation
    idx = data[data.t == 10].index.values - (SIM_SIZE - 1)

    if rand:
        random.shuffle(idx)

    if save:
        for k in range(idx.shape[0] if n_sims is None else n_sims):
            _save_simulations(k)
    if animate:
        for k in range(idx.shape[0] if n_sims is None else n_sims):
            _simulation_animation(k)


def _simulation_animation(k):
    global closed
    global data
    global idx

    pltidx = range(idx[k], idx[k] + SIM_SIZE)
    pltsquare = idx[k]

    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.mpl_connect("close_event", handle_close)

    fig.suptitle(f"Simulation {k}")

    (traj1,) = ax.plot(data.x_1[pltidx], data.y_1[pltidx], linewidth=1, color="red")
    (traj2,) = ax.plot(data.x_2[pltidx], data.y_2[pltidx], linewidth=1, color="green")
    (traj3,) = ax.plot(data.x_3[pltidx], data.y_3[pltidx], linewidth=1, color="blue")

    (sqr1,) = ax.plot(data.x_1[pltsquare], data.y_1[pltsquare], "s", color="black")
    (sqr2,) = ax.plot(data.x_2[pltsquare], data.y_2[pltsquare], "o", color="black")
    (sqr3,) = ax.plot(data.x_3[pltsquare], data.y_3[pltsquare], "^", color="black")

    (side_1_2,) = ax.plot(data.x_1[pltsquare], data.y_1[pltsquare], color="#808080", alpha=0.5, linewidth=1)
    (side_2_3,) = ax.plot(data.x_2[pltsquare], data.y_2[pltsquare], color="#808080", alpha=0.5, linewidth=1)
    (side_3_1,) = ax.plot(data.x_3[pltsquare], data.y_3[pltsquare], color="#808080", alpha=0.5, linewidth=1)

    (center1,) = ax.plot(data.x_1[pltsquare], data.y_1[pltsquare], color="#808080", alpha=0.5, linewidth=1)
    (center2,) = ax.plot(data.x_2[pltsquare], data.y_2[pltsquare], color="#808080", alpha=0.5, linewidth=1)
    (center3,) = ax.plot(data.x_3[pltsquare], data.y_3[pltsquare], color="#808080", alpha=0.5, linewidth=1)

    (cm,) = ax.plot(data.c_x[pltsquare], data.c_y[pltsquare], "o", color="#606060", markersize=4)

    # Real-time update loop
    for i in range(SIM_SIZE):
        # Trajectory 1
        x1 = np.array(data.x_1[pltsquare : pltsquare + i + 1])
        y1 = np.array(data.y_1[pltsquare : pltsquare + i + 1])

        traj1.set_xdata(x1)
        traj1.set_ydata(y1)

        sqr1.set_xdata([x1[-1]])
        sqr1.set_ydata([y1[-1]])

        # Trajectory 2
        x2 = np.array(data.x_2[pltsquare : pltsquare + i + 1])
        y2 = np.array(data.y_2[pltsquare : pltsquare + i + 1])

        traj2.set_xdata(x2)
        traj2.set_ydata(y2)

        sqr2.set_xdata([x2[-1]])
        sqr2.set_ydata([y2[-1]])

        # Trajectory 3
        x3 = np.array(data.x_3[pltsquare : pltsquare + i + 1])
        y3 = np.array(data.y_3[pltsquare : pltsquare + i + 1])

        traj3.set_xdata(x3)
        traj3.set_ydata(y3)

        sqr3.set_xdata([x3[-1]])
        sqr3.set_ydata([y3[-1]])

        # System's center of mass
        cm_x = data.c_x[pltsquare + i]
        cm_y = data.c_y[pltsquare + i]

        cm.set_xdata([cm_x])
        cm.set_ydata([cm_y])

        # Triangle Side 1 -> 2
        side_1_2.set_xdata([x1[-1], x2[-1]])
        side_1_2.set_ydata([y1[-1], y2[-1]])

        # Triangle Side 2 -> 3
        side_2_3.set_xdata([x2[-1], x3[-1]])
        side_2_3.set_ydata([y2[-1], y3[-1]])

        # Triangle Side 3 -> 1
        side_3_1.set_xdata([x3[-1], x1[-1]])
        side_3_1.set_ydata([y3[-1], y1[-1]])

        # Center Side 1
        center1.set_xdata([cm_x, x1[-1]])
        center1.set_ydata([cm_y, y1[-1]])

        # Center Side 2
        center2.set_xdata([cm_x, x2[-1]])
        center2.set_ydata([cm_y, y2[-1]])

        # Center Side 3
        center3.set_xdata([cm_x, x3[-1]])
        center3.set_ydata([cm_y, y3[-1]])

        # Rescale
        ax.relim()
        ax.autoscale_view()

        plt.draw()
        plt.pause(0.04)

        if closed:
            closed = False
            break

    plt.ioff()
    plt.show()
    if closed:
        closed = False


def _save_simulations(k):
    global data
    global idx

    # If directory doesn't exist, create it.
    if not os.path.exists("./images"):
        os.makedirs("./images")

    pltidx = range(idx[k], idx[k] + SIM_SIZE)
    pltsquare = idx[k]

    # Trajectories
    plt.plot(data.x_1[pltidx], data.y_1[pltidx])
    plt.plot(data.x_2[pltidx], data.y_2[pltidx])
    plt.plot(data.x_3[pltidx], data.y_3[pltidx])

    # Squares
    plt.plot(data.x_1[pltsquare], data.y_1[pltsquare], "s")
    plt.plot(data.x_2[pltsquare], data.y_2[pltsquare], "o")
    plt.plot(data.x_3[pltsquare], data.y_3[pltsquare], "^")

    plt.xlabel(f"id={idx[k]}")

    name = "./images/" + str(k) + ".png"
    plt.savefig(name)
    plt.figure()
