"""A real miss, explained. Three scores published on OpenML task 146822 (dataset 40984, segment v3).

scikit-learn's loader returns `region.centroid.row`, a column the dataset's own record says to
ignore. With it, no published score reproduces. Without it, all three do.   openml_segment.py
"""

import json
import urllib.request
import warnings

import numpy as np
from openml_redo import fetch, folds, load_data, modern
from scipy.io import arff
from sklearn.utils import all_estimators

API = "https://www.openml.org/api/v1/json/"
RUNS = (10560075, 10560076, 10560077)


def get(path: str) -> dict:
    return json.load(urllib.request.urlopen(API + path, timeout=60))


def main() -> None:
    warnings.simplefilter("ignore")
    record = get("data/40984")["data_set_description"]["ignore_attribute"]
    flags = [f["name"] for f in get("data/features/40984")["data_features"]["feature"]
             if f["is_ignore"] == "true"]
    print("columns the record says to ignore:", record, "\ncolumns flagged as ignored:", flags)
    given = get("task/146822")["task"]["input"]
    split = next(i for i in given if i["name"] == "estimation_procedure")["estimation_procedure"]
    X, y = load_data(40984, "class")
    parts, known = folds(split["data_splits_url"]), dict(all_estimators())
    for run_id in RUNS:
        run = get(f"run/{run_id}")["run"]
        name = run["flow_name"].split(".")[-1].split("(")[0]
        recorded = {p["name"]: p.get("value") for p in run["parameter_setting"]}
        settings, _ = modern(known[name], recorded)
        if settings.get("decision_function_shape", "") is None:
            del settings["decision_function_shape"]
        files = {f["name"]: f["url"] for f in run["output_data"]["file"]}
        rows = arff.loadarff(open(fetch(files["predictions"])))[0]
        # This uploader's files have the prediction and the true answer in each other's column.
        names = np.unique(rows["prediction"])
        theirs = np.empty(len(y), int)
        theirs[rows["row_id"].astype(int)] = np.searchsorted(names, rows["correct"])
        print(f"\n{run_id} {name}: published {np.mean(theirs == y):.4f}")
        for label, data in (("as loaded", X), ("without region.centroid.row", X[:, 1:])):
            ours = np.empty(len(y), int)
            for a, b in parts:
                model = known[name](**settings, random_state=int(recorded["random_state"]))
                ours[b] = model.fit(data[a], y[a]).predict(data[b])
            print(f"   {label:28s} {np.mean(ours == y):.4f}, "
                  f"same prediction as the published run on {np.mean(ours == theirs):.1%} of rows")


if __name__ == "__main__":
    main()
