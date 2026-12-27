"""Étapes 13-14 : séparation par participant, entraînement de M1 à M4, modèle final M4."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import config as C
import features as F

MODELS = {
    "M1": ("pixels", "knn"), "M2": ("pixels", "svm"),
    "M3": ("hog", "knn"), "M4": ("hog", "svm"),
}
FINAL = "M4"        # fixé à l'avance (aucun réglage sur le participant de test)


def build(kind):
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    return SVC(kernel="rbf", C=10, gamma="scale")


def split(participants):
    train = np.isin(participants, C.TRAIN_PARTICIPANTS)
    test = participants == C.TEST_PARTICIPANT
    return train, test


def main():
    images, y, participants, paths = F.load_dataset()
    train, test = split(participants)
    _, warnings = F.check_dataset(y, participants, paths)
    if warnings:
        details = "\n".join(f"  - {warning}" for warning in warnings)
        raise SystemExit(
            "Dataset incomplet : entraînement annulé. "
            "Chaque participant doit avoir au moins 50 images par geste "
            "réparties sur au moins deux sessions.\n" + details
        )
    if not train.any() or not test.any():
        raise SystemExit(
            "Séparation invalide : participants 01 et 02 pour l'entraînement, "
            "participant 03 pour le test."
        )
    print(f"Train : {train.sum()} images | Test : {test.sum()} images")
    Path("models").mkdir(exist_ok=True)
    X = {name: np.array([fn(i) for i in images]) for name, fn in F.EXTRACTORS.items()}
    for name, (feat, kind) in MODELS.items():
        model = build(kind).fit(X[feat][train], y[train])
        bundle = {"model": model, "features": feat, "name": name,
                  "params": {"classifier": model.get_params(), "hog": C.HOG_PARAMS,
                             "size": C.SIZE}}
        joblib.dump(bundle, f"models/{name}.joblib")
        if name == FINAL:
            joblib.dump(bundle, "models/final.joblib")
        print(name, feat, kind, "entraîné")


if __name__ == "__main__":
    main()
