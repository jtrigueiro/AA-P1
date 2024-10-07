import pandas as pd


def _get_modified_test_csv():
    sub = pd.read_csv("./data/X_test.csv")
    sub = sub.copy().drop("Id", axis=1)

    return sub


def generate_submission(model):
    print("Generating submission...")
    submission = pd.DataFrame(model.predict(_get_modified_test_csv()))
    submission.to_csv("./data/submission.csv", header=True)
