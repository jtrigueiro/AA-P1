import pandas as pd

from data_preprocessing import data_engineering_process


def _get_modified_test_csv():
    x_train = pd.read_csv("./data/X_train.csv", nrows=0)  # Read only the headers
    x_test_empty = pd.DataFrame(columns=x_train.columns).drop("Id", axis=1)

    x_test_raw = pd.read_csv("./data/X_test.csv").drop("Id", axis=1)
    x_test_raw = pd.concat([x_test_empty, x_test_raw], ignore_index=True)

    x_test, _ = data_engineering_process(X_raw=x_test_raw)

    return x_test


def _submission_processing(sub):
    """
    In this function, change the shape of the submission DataFrame to accomodate it
    to the format we want for submission.
    """

    # Trim Columns - Not all columns are used for the final submission
    sub = sub.drop(["c_x", "c_y"], axis=1)

    return sub


def generate_submission(model):
    print("Generating submission...")

    y_cols = pd.read_csv("./data/y.csv", nrows=0).columns  # Read the header of the output only
    print(y_cols)

    submission = pd.DataFrame(model.predict(_get_modified_test_csv()), columns=y_cols)

    submission = _submission_processing(submission)

    submission.to_csv("./data/submission.csv", header=True, index_label="Id")

    print("Submission generated.")
