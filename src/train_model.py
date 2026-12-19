import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROC = os.path.join("dataset", "processed")
MODEL_PATH = os.path.join("models", "sign_classifier.pkl")
OWN_WEIGHT = 4      # your own samples count 4 times more than one dataset image


def load(name):
    path = os.path.join(PROC, f"landmarks_{name}.csv")
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path, header=None)
    return df.iloc[:, 1:].values, df.iloc[:, 0].astype(str).values


def show_confused(y_true, y_pred, top=8):
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = [(cm[i][j], labels[i], labels[j])
             for i in range(len(labels)) for j in range(len(labels))
             if i != j and cm[i][j] > 0]
    pairs.sort(reverse=True)
    print("Most confused (true -> predicted):")
    for count, t, p in pairs[:top]:
        print(f"  {t} -> {p}: {count} times")


def main():
    Xd, yd = load("training")
    Xo, yo = load("own_train")

    if Xo is not None:
        X = np.vstack([Xd, Xo])
        y = np.concatenate([yd, yo])
        w = np.concatenate([np.ones(len(yd)), np.full(len(yo), OWN_WEIGHT)])
        print("Dataset rows:", len(yd), "| Own rows:", len(yo))
    else:
        X, y, w = Xd, yd, np.ones(len(yd))
        print("No own samples found, training on the dataset only")

    model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    model.fit(X, y, sample_weight=w)

    Xt, yt = load("testing")
    print("\nAccuracy on dataset test set:",
          round(accuracy_score(yt, model.predict(Xt)) * 100, 2), "%")

    Xw, yw = load("own_test")
    if Xw is not None:
        pred = model.predict(Xw)
        print("Accuracy on YOUR webcam test set:",
              round(accuracy_score(yw, pred) * 100, 2), "%")
        print(classification_report(yw, pred, zero_division=0))
        show_confused(yw, pred)
    else:
        print("No own_test set yet, so this number says little about live use")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("\nModel saved to", MODEL_PATH)


if __name__ == "__main__":
    main()