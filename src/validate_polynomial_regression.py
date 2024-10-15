import sys
import joblib
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from model_training import my_train_val_test_split, train_model
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import RidgeCV, Lasso
from data_preprocessing import generate_training_data

graphs_path = "./graphs/"
stats_path = "./stats/"

X, y = generate_training_data(pd.read_csv("./data/X_train.csv"))

n_runs = 3
show_graphs = False
save_graphs = True

regressors = [LinearRegression(), RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])]  # , Lasso(1.0)]
degrees = range(1, 3)
scalers = [None, StandardScaler()]

# 3D Matrix of best rmse's. runs x regressors x degrees x scalers
rmse_matrix = np.zeros((n_runs, len(regressors), len(degrees), len(scalers)))


def plot_y_yhat(y_val, y_pred, regressor, scaler, show_graphs, save_graphs):
    if show_graphs:
        run_comparisons = input("Show y-y hat plot? (y/n): ").strip().lower()
    if save_graphs or run_comparisons == "y" or run_comparisons == "yes":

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
        if show_graphs:
            plt.show()
        if save_graphs:
            if scaler:
                plt.savefig(graphs_path + str(regressor) + "_y-yhat_wscaler.png", bbox_inches="tight")
            else:
                plt.savefig(graphs_path + str(regressor) + "_y-yhat_woscaler.png", bbox_inches="tight")


def show_save_graphs(show_graphs, save_graphs):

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
                    plt.savefig(graphs_path + str(reg) + "_graph_" + str(scal) + ".png", bbox_inches="tight")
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
                        plt.savefig(graphs_path + str(reg) + "_graphs_" + str(scal) + ".png", bbox_inches="tight")
                        plt.clf()

                    # Histograms: Show a graphical distribution of the best degrees
                    if show_graphs:
                        see_distribution = input("Show distribution graph? (y/n): ").strip().lower()
                    if save_graphs or see_distribution == "y" or see_distribution == "yes":
                        plt.figure(figsize=(10, 6))
                        sns.histplot(best_degrees, bins=max(degree_range), kde=False)
                        plt.title("Degree distribution")
                        plt.xlabel("Degree")
                        plt.ylabel("Frequency")
                        if show_graphs:
                            plt.show()
                        if save_graphs:
                            if scaler:
                                plt.savefig(
                                    graphs_path + str(regressor) + "_histogram_wscaler.png", bbox_inches="tight"
                                )
                            else:
                                plt.savefig(
                                    graphs_path + str(regressor) + "_histogram_woscaler.png", bbox_inches="tight"
                                )


def print_model_stats(model):
    regressor = model.named_steps["model"].estimator
    degree = model.named_steps["poly"].degree
    scaler = model.named_steps["scaler"]
    print(f"Model Params:\n   - regressor: {regressor}\n   - degree:    {degree}\n   - scaler:    {scaler}")


def print_rmse_matrix():
    for run in range(n_runs):
        print(f"===== RMSE Matrix Run {run+1} =====")
        for r_idx, reg in enumerate(rmse_matrix[run]):
            print(f"----- Regressor {regressors[r_idx]} -----")
            for j, deg in enumerate(rmse_matrix[run][r_idx]):
                print(f"deg {degrees[j]}: {deg}")
            print()


def validate_poly_regression(X_train, Y_train, X_val, Y_val, regressor, scaler, max_features, cur_run=None):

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


def find_best_model(X, y, dsize, max_features, cur_run):

    X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y, dataset_size=dsize)

    params = [(r, s) for r in regressors for s in scalers]

    best_val_rmse = np.inf
    best_model = None

    for param in params:
        r, s = param
        print(f"Testing - regressor: {r}/ scaler: {s}")

        model, val_rmse = validate_poly_regression(X_train, Y_train, X_val, Y_val, r, s, max_features, cur_run)

        print("")

        if val_rmse < best_val_rmse:
            best_model = model
            best_val_rmse = val_rmse

    # Evaluate how well the chosen model generalizes
    Y_test_pred = best_model.predict(X_test)
    test_rmse = root_mean_squared_error(Y_test, Y_test_pred)

    return best_model, best_val_rmse, test_rmse


def mult_find_best_model(n_runs, dsize, max_features):
    best_rmse = np.inf
    best_model = None
    best_run = None

    for i in range(n_runs):
        print(f"===== Run {i+1}/{n_runs} =====")
        model, val_rmse, test_rmse = find_best_model(X, y, dsize, max_features, i)

        print(f"vvvvv Best model of run {i+1} val_rmse: {val_rmse}")
        print_model_stats(model)
        print(f"With a test_rmse of {test_rmse}")

        print("\n")

        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_model = model
            best_run = i

    print("vvvvv Best Model Overall")
    print_model_stats(best_model)
    print(f"Best test_rmse: {best_rmse} from run {best_run+1}.\n")

    model_path = "./models/best_model.joblib"
    joblib.dump(best_model, model_path)

    # Show or save informative graphs
    if show_graphs or save_graphs:
        show_save_graphs(show_graphs, save_graphs)

    # Show the y-y hat plot
    # if show_graphs or save_graphs:
    #     X_train, Y_train, X_val, Y_val, X_test, Y_test = dataset_splits[max_index]
    #     plot_y_yhat(Y_val, best_Y_pred_list[max_index], regressor, scaler, show_graphs, save_graphs)

    return best_model, best_rmse


with open("./stats/best_model_output.txt", "w") as f:
    sys.stdout = f
    mult_find_best_model(n_runs, 0.3, None)
    print_rmse_matrix()


def validate_poly_regression_old(
    X_train, Y_train, X_val, Y_val, X_test, Y_test, regressor, degrees, max_features, scaler, verbose
):
    # If there is no regressor, use Linear Regression
    if regressor is None:
        regressor = LinearRegression()

    best_degree = 0
    best_rmse = np.inf
    best_Y_pred = None
    best_test_rmse = np.inf
    degree_list = []
    rmse_list = []

    # Test the model for each degree
    for i in degrees:
        # Train the model
        if scaler:
            model = Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=i)),
                    ("scaler", StandardScaler()),
                    ("model", MultiOutputRegressor(regressor, n_jobs=-1)),
                ]
            )
        else:
            model = Pipeline(
                [("poly", PolynomialFeatures(degree=i)), ("model", MultiOutputRegressor(regressor, n_jobs=-1))]
            )

        # Training
        Y_pred = train_model(model, X_train, Y_train, X_val)

        # Get the number of features
        n_features = model.named_steps["poly"].n_output_features_

        # Save the best degree run
        rmse = np.sqrt(mean_squared_error(Y_val, Y_pred))
        degree_list.append(i)
        rmse_list.append(rmse)
        if rmse < best_rmse:
            best_rmse = rmse
            best_Y_pred = Y_pred
            best_degree = i
            best_test_rmse = np.sqrt(mean_squared_error(Y_test, model.predict(X_test)))

        # Print the results for the current degree
        if verbose:
            print(f"Degree: {i}, Number of Features: {n_features}, RMSE on val: {rmse}")

        # Stop if the number of features is higher than the max
        if max_features != None and n_features > max_features:
            break

    if verbose:
        print(
            f"\nBest degree of this run was: {best_degree} with test RMSE : {best_test_rmse}, and with val RMSE : {best_rmse}\n\n"
        )
    return best_degree, best_test_rmse, best_rmse, degree_list, rmse_list, best_Y_pred


# Test poly regression multiple times
def test_multiple_times_old(
    times,
    degree_range,
    regressor=None,
    dataset_size=0.3,
    dataset_splits=[],
    scaler=True,
    verbose=True,
    show_graphs=True,
    save_graphs=False,
    save_stats=False,
):
    best_degrees = []  # List to hold all best degrees from each degrees run
    best_test_rmse_list = []  # List to hold all best test RMSE from each degrees run
    best_val_rmse_list = []  # List to hold all best val RMSE from each degrees run
    degree_lists = []  # List to hold all degree lists from each degrees run
    rmse_lists = []  # List to hold all RMSE lists from each degrees run
    best_Y_pred_list = []  # List to hold all best Y_pred from each degrees run

    # Test the poly regression multiple times
    for i in range(times):
        print(f"===== Test {i+1} of {times} =====")

        # Get the corresponding data split
        X_train, Y_train, X_val, Y_val, X_test, Y_test = dataset_splits[i]

        # Check the best degree for each run
        best_degree, best_test_rmse, best_val_rsme, degree_list, rmse_list, best_Y_pred = validate_poly_regression_old(
            X_train, Y_train, X_val, Y_val, X_test, Y_test, regressor, degree_range, None, scaler, verbose
        )

        # Save the best degree, RMSE for each run and Y_pred
        best_degrees.append(best_degree)
        best_test_rmse_list.append(best_test_rmse)
        best_val_rmse_list.append(best_val_rsme)
        best_Y_pred_list.append(best_Y_pred)

        # Append the lists for plotting later
        degree_lists.append(degree_list)
        rmse_lists.append(rmse_list)

    # Find the minimum RMSE
    min_rmse = min(best_test_rmse_list)
    max_index = best_test_rmse_list.index(min_rmse)
    print(f"\n==> The overall lowest RMSE is: {min_rmse} at degree {best_degrees[max_index]}\n")


# Test different combinations of regressors with or without scaler
def test_combinations_old(times, degree_range, dataset_size, scaler, verbose, show_graphs, save_graphs, save_stats):
    regressors = [LinearRegression(), RidgeCV(alphas=[0.1, 1.0, 10.0]), Lasso(1.0)]
    dataset_splits = []

    train_data = pd.read_csv("./data/X_train.csv")
    # Load and split the data
    X, y = generate_training_data(train_data)

    # split the data n times and save the splits to an array
    for i in range(times):
        X_train, Y_train, X_val, Y_val, X_test, Y_test = my_train_val_test_split(X, y, dataset_size=dataset_size)
        dataset_splits.append((X_train, Y_train, X_val, Y_val, X_test, Y_test))

    for regressor in regressors:
        # Test with and without scaler
        if scaler:
            test_multiple_times_old(
                times,
                degree_range,
                regressor,
                dataset_size,
                dataset_splits,
                True,
                verbose,
                show_graphs,
                save_graphs,
                save_stats,
            )
            test_multiple_times_old(
                times,
                degree_range,
                regressor,
                dataset_size,
                dataset_splits,
                False,
                verbose,
                show_graphs,
                save_graphs,
                save_stats,
            )
        else:  # Test without scaler
            test_multiple_times_old(
                times,
                degree_range,
                regressor,
                dataset_size,
                dataset_splits,
                False,
                verbose,
                show_graphs,
                save_graphs,
                save_stats,
            )


# times | degree_range | dataset_size | scaler | verbose | show_graphs | save_graphs | save_stats
# test_combinations_old(10, range(1, 4), 0.01, False, True, False, True, True)
