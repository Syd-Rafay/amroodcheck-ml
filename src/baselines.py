"""Extract foreground color features and fit SVM and Random Forest using training groups only."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import ROOT, prepare

NAMES = [f"{channel}_{stat}" for stat in ("mean", "std") for channel in "RGBHSV"] + ["dark_fraction"]


def features(path: Path, wb: bool) -> np.ndarray:
    image, mask = prepare(path, white_balance=wb)
    pixels = np.column_stack((np.asarray(image)[mask], np.asarray(image.convert("HSV"))[mask]))
    return np.r_[pixels.mean(axis=0), pixels.std(axis=0), (pixels[:, 5] < 80).mean()]


def fit_models(data: pd.DataFrame, wb: bool, save: bool):
    suffix = "_wb" if wb else ""
    columns = [name + suffix for name in NAMES]
    data[columns] = np.array([features(ROOT / path, wb) for path in data["filepath"]])
    train = data.query("split == 'train'")
    for name, model, grid in [
        ("svm", SVC(probability=True, random_state=42), {"svc__C": [1, 10]}),
        ("forest", RandomForestClassifier(n_estimators=80, random_state=42), {"randomforestclassifier__max_depth": [5, None]}),
    ]:
        search = GridSearchCV(
            make_pipeline(StandardScaler(), model),
            grid,
            cv=GroupKFold(3),
            scoring="accuracy",
            error_score="raise",
        )
        search.fit(train[columns], train["label"], groups=train["guava_id"])
        print(f"{name}{suffix}: best_params={search.best_params_}, cv_acc={search.best_score_:.4f}")
        if save:
            out_path = ROOT / f"outputs/models/{name}{suffix}.joblib"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(search.best_estimator_, out_path)


if __name__ == "__main__":
    data = pd.read_csv(ROOT / "data/dataset.csv")
    small = data.query("split == 'train'").drop_duplicates("guava_id").groupby("label").head(8).copy()
    fit_models(small, wb=False, save=False)
    for wb in [False, True]:
        fit_models(data, wb=wb, save=True)
    data.to_csv(ROOT / "data/dataset.csv", index=False)
    print("Updated data/dataset.csv with color features (WB off and on).")
