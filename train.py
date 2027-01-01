"""Train the URL-only model and report how much of its score comes from a dataset shortcut."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from features import FEATURES

DATASET = "dataset_full.csv"
MODEL = "phishing_model.pkl"


def report(name, truth, predicted):
    print(
        f"{name:<34} accuracy {accuracy_score(truth, predicted):.3f}  "
        f"precision {precision_score(truth, predicted, zero_division=0):.3f}  "
        f"recall {recall_score(truth, predicted):.3f}  (n={len(truth)})"
    )


def fit(X, y):
    return RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1
    ).fit(X, y)


def main():
    # Drop identical rows first, so that no test row is a copy of a training row.
    data = pd.read_csv(DATASET).drop_duplicates()
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["phishing"]
    )
    everything = [c for c in data.columns if c != "phishing"]
    truth = test["phishing"]

    full = fit(train[everything], train["phishing"])
    model = fit(train[FEATURES], train["phishing"])
    has_path = (test["directory_length"] >= 0).astype(int)
    predicted = pd.Series(model.predict(test[FEATURES]), index=test.index)
    full_predicted = pd.Series(full.predict(test[everything]), index=test.index)

    report("All 111 features", truth, full_predicted)
    report("URL-only features (this model)", truth, predicted)
    report("Baseline: 'has a path' = phishing", truth, has_path)
    print("\nOnly test URLs that have a path:")
    hard = has_path == 1
    report("All 111 features", truth[hard], full_predicted[hard])
    report("URL-only features (this model)", truth[hard], predicted[hard])
    report("Baseline: always phishing", truth[hard], has_path[hard])

    joblib.dump(model, MODEL, compress=3)
    print(f"\nSaved {MODEL}")


if __name__ == "__main__":
    main()
