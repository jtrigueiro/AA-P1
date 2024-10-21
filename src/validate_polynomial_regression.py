import os
import sys
import joblib
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from data_preprocessing import generate_training_data
from model_training import my_train_val_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import RidgeCV, Lasso

plots_path = "./validate/plots/"
stats_path = "./validate/stats/"

# ===== Configuration Zone =====

n_runs = 10
data_size = 0.3
show_graphs = False
save_graphs = True

regressors = [LinearRegression(), RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0]), Lasso(1.0)]
degrees = range(1, 4)
scalers = [None, StandardScaler()]

# ===============================

X, y = generate_training_data(pd.read_csv("./data/X_train.csv"))

# 3D Matrix of best rmse's. runs x regressors x degrees x scalers
rmse_matrix = np.zeros((n_runs, len(regressors), len(degrees), len(scalers)))


def _plot_y_yhat(model):
    _, _, X_val, Y_val, _, _ = my_train_val_test_split(X, y, train_size=0.1, val_size=0.9)

    Y_pred = model.predict(X_val)

    if show_graphs:
        run_comparisons = input("Show y-y hat plot? (y/n): ").strip().lower()
    if save_graphs or run_comparisons == "y" or run_comparisons == "yes":
        labels = y.columns
        MAX = 500

        y_val = np.array(Y_val)
        y_pred = np.array(Y_pred)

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

        if show_graphs:
            plt.show()
        if save_graphs:
            plt.savefig(plots_path + "best_model_y-yhat.png", bbox_inches="tight")


def _show_save_graphs(show_graphs, save_graphs):

    # Show the comparison of all runs in separate graphs
    if show_graphs:
        run_comparisons = input("Show run comparisons? (y/n): ").strip().lower()

    if save_graphs or run_comparisons == "y" or run_comparisons == "yes":
        num_runs = len(rmse_matrix)  # Dynamic number of runs
        n_cols = 2  # Set number of columns to 2
        n_rows = (num_runs + 1) // n_cols  # Calculate number of rows needed

        # For each (regressor, scaler), draw 'n_runs' plots with x->degree, y->rmse
        for r_idx, reg in enumerate(regressors):
            for s_idx, scal in enumerate(scalers):
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 8))

                # Flatten the axes array for easier indexing
                axes = axes.flatten()

                # Loop through each run and plot on the respective subplot
                for run in range(num_runs):
                    axes[run].plot(
                        degrees, rmse_matrix[run, r_idx, :, s_idx], marker="o", linestyle="-", label=f"Run {run+1}"
                    )

                    axes[run].set_title(f"Run {run+1} (Scaler: {scal})")
                    axes[run].set_xlabel("Degree")
                    axes[run].set_ylabel("RMSE")
                    axes[run].grid(True)

                # Remove any unused subplots
                if num_runs < len(axes):
                    for j in range(num_runs, len(axes)):
                        fig.delaxes(axes[j])

                # Adjust layout to avoid overlapping
                plt.tight_layout()

                # Save Stuff
                if show_graphs:
                    plt.show()
                if save_graphs:
                    plt.savefig(plots_path + str(reg) + "_" + str(scal) + "_graph.png", bbox_inches="tight")
                    plt.clf()

                # Now all in one single chart
                if show_graphs:
                    run_comparisons_same_graph = input("Show run comparisons? (only 1 graph) (y/n): ").strip().lower()
                if save_graphs or run_comparisons_same_graph == "y" or run_comparisons_same_graph == "yes":
                    # Additional plot for all runs in one graph
                    plt.figure(figsize=(10, 6))
                    for run in range(num_runs):
                        plt.plot(
                            degrees, rmse_matrix[run, r_idx, :, s_idx], marker="o", linestyle="-", label=f"Run {run+1}"
                        )  # Add the label for the legend

                    plt.title("RMSE for All Runs")
                    plt.xlabel("Degree")
                    plt.ylabel("RMSE")
                    plt.legend()
                    plt.grid(True)

                    if show_graphs:
                        plt.show()
                    if save_graphs:
                        plt.savefig(plots_path + str(reg) + "_" + str(scal) + "_graphs.png", bbox_inches="tight")
                        plt.clf()

                # Histograms: Show a graphical distribution of the best degrees
                if show_graphs:
                    see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
                if save_graphs or see_distribution == "y" or see_distribution == "yes":
                    best_degrees = []
                    for run in range(n_runs):
                        deg_by_scal = rmse_matrix[run, r_idx, :, s_idx]
                        max_coord = np.argmin(deg_by_scal)
                        best_degrees.append(max_coord + min(degrees))

                    plt.figure(figsize=(10, 6))
                    sns.histplot(best_degrees, bins=len(degrees), kde=False)

                    plt.title("Degree distribution")
                    plt.xlabel("Degree")
                    plt.ylabel("Frequency")

                    if show_graphs:
                        plt.show()
                    if save_graphs:
                        plt.savefig(plots_path + str(reg) + "_" + str(scal) + "_histogram.png", bbox_inches="tight")
                        plt.clf()


def _print_model_stats(model):
    regressor = model.named_steps["model"].estimator
    degree = model.named_steps["poly"].degree
    scaler = model.named_steps["scaler"]
    print(f"Model Params:\n   - regressor: {regressor}\n   - degree:    {degree}\n   - scaler:    {scaler}")


def _print_rmse_matrix():
    for run in range(n_runs):
        print(f"===== RMSE Matrix Run {run+1} =====")
        for r_idx, reg in enumerate(rmse_matrix[run]):
            print(f"----- Regressor {regressors[r_idx]} -----")
            for j, deg in enumerate(rmse_matrix[run][r_idx]):
                print(f"deg {degrees[j]}: {deg}")
            print()


def _validate_poly_regression(X_train, Y_train, X_val, Y_val, regressor, scaler, max_features, cur_run=None):

    r_idx = regressors.index(regressor)
    s_idx = scalers.index(scaler)

    best_val_rmse = np.inf
    best_model = None

    for d in degrees:
        d_idx = d - min(degrees)

        model = Pipeline(
            [
                ("scaler", scaler),
                ("poly", PolynomialFeatures(degree=d)),
                ("model", MultiOutputRegressor(regressor, n_jobs=-1)),
            ]
        )

        # Training the model
        model.fit(X_train, Y_train)

        # Predicting from Validation Set
        Y_val_pred = model.predict(X_val)

        # Get the number of features
        n_features = model.named_steps["poly"].n_output_features_

        # Stop if the number of features is higher than the max
        if max_features != None and n_features > max_features:
            break

        val_rmse = root_mean_squared_error(Y_val, Y_val_pred)

        if cur_run != None:
            rmse_matrix[cur_run, r_idx, d_idx, s_idx] = val_rmse

        print(f"    - degree: {d} / val_rmse: {val_rmse}")

        if val_rmse < best_val_rmse:
            best_model = model
            best_val_rmse = val_rmse

    return best_model, best_val_rmse


def _find_best_model(X, y, dsize, max_features, cur_run):
    """
    Finds the best model for a set of regressors, scalers and degrees.
    """

    X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y, dataset_size=dsize)

    params = [(r, s) for r in regressors for s in scalers]

    best_val_rmse = np.inf
    best_model = None

    for param in params:
        r, s = param
        print(f"Testing - regressor: {r}/ scaler: {s}")

        model, val_rmse = _validate_poly_regression(X_train, Y_train, X_val, Y_val, r, s, max_features, cur_run)

        print("")

        if val_rmse < best_val_rmse:
            best_model = model
            best_val_rmse = val_rmse

    # Evaluate how well the chosen model generalizes
    Y_test_pred = best_model.predict(X_test)
    test_rmse = root_mean_squared_error(Y_test, Y_test_pred)

    return best_model, best_val_rmse, test_rmse


def _mult_find_best_model(n_runs, dsize, max_features):
    """
    Does multiple runs of _find_best_model and chooses the overall best
    """

    best_rmse = np.inf
    best_model = None
    best_run = None

    for i in range(n_runs):
        print(f"===== Run {i+1}/{n_runs} =====")
        model, val_rmse, test_rmse = _find_best_model(X, y, dsize, max_features, i)

        print(f"vvvvv Best model of run {i+1} val_rmse: {val_rmse}")
        _print_model_stats(model)
        print(f"With a test_rmse of {test_rmse}")

        print("\n")

        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_model = model
            best_run = i

    print("vvvvv Best Model Overall")
    _print_model_stats(best_model)
    print(f"Best test_rmse: {best_rmse} from run {best_run+1}.\n")

    model_path = "./models/best_model.joblib"
    joblib.dump(best_model, model_path)

    # Show or save informative graphs
    if show_graphs or save_graphs:
        _show_save_graphs(show_graphs, save_graphs)

    # Show the y-y hat plot
    if show_graphs or save_graphs:
        _plot_y_yhat(model)

    return best_model, best_rmse


if not os.path.exists(plots_path):
    os.makedirs(plots_path)
if not os.path.exists(stats_path):
    os.makedirs(stats_path)

with open(f"{stats_path}best_model_output.txt", "w") as f:
    sys.stdout = f
    _mult_find_best_model(n_runs, data_size, None)
    # _print_rmse_matrix()
