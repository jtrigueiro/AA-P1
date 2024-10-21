import pandas as pd

from data_processing.data_preprocessing import data_engineering_process


def _get_modified_test_csv():
    cols = pd.read_csv("./data/X_train.csv", nrows=0).columns  # Read only the headers
    x_test = pd.DataFrame(columns=cols).drop("Id", axis=1)

    x_test_raw = pd.read_csv("./data/X_test.csv").drop("Id", axis=1)

    x_test[x_test_raw.columns] = x_test_raw.copy()

    x_test, _ = data_engineering_process(X_raw=x_test)

    return x_test


def _submission_processing(sub):
    """
    In this function, change the shape of the submission DataFrame to accomodate it
    to the format we want for submission.
    """

    # Trim Columns - Not all columns are used for the final submission
    if "c_x" in sub and "c_y" in sub:
        sub = sub.drop(["c_x", "c_y"], axis=1)

    return sub


def generate_submission(model):
    print("Generating submission...")

    y_cols = pd.read_csv("./data/y.csv", nrows=0).columns  # Read the header of the output only

    submission = pd.DataFrame(model.predict(_get_modified_test_csv()), columns=y_cols)

    submission = _submission_processing(submission)

    submission.to_csv("./data/submission.csv", header=True, index_label="Id")

    print("Submission generated.")
