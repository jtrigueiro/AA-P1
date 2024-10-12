import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import numpy as np


def model_stats(X_test, Y_test, Y_pred):
    # Metrics for each label
    _process_num_stats(Y_test, Y_pred)

    print()  # New line

    # Predicted vs True graphs
    view_pred_vs_true = input("Show predicted vs true values graph? (y/n): ").strip().lower()
    if view_pred_vs_true == "y" or view_pred_vs_true == "yes":
        plot_y_yhat(Y_test, Y_pred)

    # Present Plots
    view_plot = input("Show predicted vs true side by side? (y/n): ").strip().lower()
    if view_plot == "y" or view_plot == "yes":
        _present_results(X_test, Y_test, Y_pred)


def _process_num_stats(Y_test, Y_pred):
    r2 = r2_score(Y_test, Y_pred, multioutput="raw_values")
    mse = mean_squared_error(Y_test, Y_pred, multioutput="raw_values")
    mae = mean_absolute_error(Y_test, Y_pred, multioutput="raw_values")

    # Print results
    print()
    print("===== Stats per label =====")
    print(f"R^2 score per label: {r2}")
    print(f"Mean Squared Error per label: {mse}")
    print(f"Mean Absolute Error per label: {mae}")

    # Metrics for all labels
    r2_avg = r2_score(Y_test, Y_pred)
    mse_avg = mean_squared_error(Y_test, Y_pred)
    mae_avg = mean_absolute_error(Y_test, Y_pred)

    # Print results
    print()
    print("===== Overall Stats =====")
    print(f"\nAverage R^2 score: {r2_avg}")
    print(f"Average Mean Squared Error: {mse_avg}")
    print(f"Average Mean Absolute Error: {mae_avg}")
    print(f"RMSE: {np.sqrt(mse_avg)}")


def _present_results(X_test, Y_test, Y_pred):

    X_test = pd.DataFrame(X_test)
    Y_test = pd.DataFrame(Y_test)
    Y_pred = pd.DataFrame(Y_pred)

    for i in range(len(X_test)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))  # 1 row, 2 columns

        ex = X_test.iloc[i]
        tst = Y_test.iloc[i]
        pred = Y_pred.iloc[i]

        # First plot (left)
        ax1.plot(tst["x_1"], tst["y_1"], "s")
        ax1.plot(tst["x_2"], tst["y_2"], "o")
        ax1.plot(tst["x_3"], tst["y_3"], "^")
        
        if "c_x" in tst and "c_y" in tst:
            c_x, c_y = tst["c_x"], tst["c_y"]
        else:
            c_x, c_y = calculate_centroid(tst)
            
        c_x, c_y = calculate_centroid(tst)
        ax1.plot(c_x, c_y, "*")

        ax1.set_title("Test Values")
        ax1.grid()

        # Second plot (right)
        ax2.plot(pred[0], pred[1], "s")
        ax2.plot(pred[2], pred[3], "o")
        ax2.plot(pred[4], pred[5], "^")
        ax2.plot(c_x, c_y, "*")

        ax2.set_title("Predicted Values")
        ax2.grid()

        fig.suptitle(
            f"Initial Position: \nt={ex['t']}\nx0_1={ex['x_1']}, y0_1={ex['y_1']}\nx0_2={ex['x_2']}, y0_2={ex['y_2']}\nx0_3={ex['x_3']}, y0_3={ex['y_3']}"
        )

        # Display the plots
        plt.tight_layout()
        plt.show()


def plot_y_yhat(y_val, y_pred, plot_title="plot"):

    labels = ["x_1", "y_1", "x_2", "y_2", "x_3", "y_3"]
    MAX = 500

    y_val = np.array(y_val)
    y_pred = np.array(y_pred)

    if len(y_val) > MAX:
        idx = np.random.choice(len(y_val), MAX, replace=False)
    else:
        idx = np.arange(len(y_val))

    plt.figure(figsize=(10, 10))
    for i in range(6):
        x0 = np.min(y_val[idx, i])
        x1 = np.max(y_val[idx, i])
        plt.subplot(3, 2, i + 1)
        plt.scatter(y_val[idx, i], y_pred[idx, i])
        plt.xlabel("True " + labels[i])
        plt.ylabel("Predicted " + labels[i])
        plt.plot([x0, x1], [x0, x1], color="red")
        plt.axis("square")

    # plt.savefig(plot_title + '.pdf')
    plt.show()


def calculate_centroid(tst):
    
    x1, y1 = tst['x_1'], tst['y_1']
    x2, y2 = tst['x_2'], tst['y_2']
    x3, y3 = tst['x_3'], tst['y_3']
    
    c_x = (x1 + x2 + x3) / 3
    c_y = (y1 + y2 + y3) / 3
    
    return c_x, c_y