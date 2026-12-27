
import joblib
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from prepare_dataset import prepare_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

HOG_PARAMETERS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}


def create_models():

    models = {
        "Pixels + KNN": {
            "model": KNeighborsClassifier(n_neighbors=5),
            "feature_type": "pixels",
            "feature_params": {
                "image_size": (64, 64),
                "normalization": "divide_by_255"
            },
            "classifier": "KNN",
            "classifier_params": {
                "n_neighbors": 5
            }
        },

        "Pixels + SVM": {
            "model": SVC(
                kernel="rbf",
                C=10,
                gamma="scale"
            ),
            "feature_type": "pixels",
            "feature_params": {
                "image_size": (64, 64),
                "normalization": "divide_by_255"
            },
            "classifier": "SVM",
            "classifier_params": {
                "kernel": "rbf",
                "C": 10,
                "gamma": "scale"
            }
        },

        "HOG + KNN": {
            "model": KNeighborsClassifier(n_neighbors=5),
            "feature_type": "hog",
            "feature_params": HOG_PARAMETERS,
            "classifier": "KNN",
            "classifier_params": {
                "n_neighbors": 5
            }
        },

        "HOG + SVM": {
            "model": SVC(
                kernel="rbf",
                C=10,
                gamma="scale"
            ),
            "feature_type": "hog",
            "feature_params": HOG_PARAMETERS,
            "classifier": "SVM",
            "classifier_params": {
                "kernel": "rbf",
                "C": 10,
                "gamma": "scale"
            }
        }
    }

    return models


def train_models(X_pixels, X_hog, y):

    models = create_models()

    for name, info in models.items():

        print(f"\nEntraînement : {name}")

        if info["feature_type"] == "pixels":
            X_train = X_pixels
        else:
            X_train = X_hog

        info["model"].fit(X_train, y)

        print(f"{name} entraîné avec succès.")

    return models


def save_models(models):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, info in models.items():

        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
            + ".joblib"
        )

        filepath = MODELS_DIR / filename

        joblib.dump(info, filepath)

        print(f"Modèle sauvegardé : {filepath}")


    # Sans validation supplémentaire, M4 est fixé à l'avance.
    final_model = models["HOG + SVM"]

    final_filepath = MODELS_DIR / "final_model.joblib"

    joblib.dump(final_model, final_filepath)

    print("\nModèle final sauvegardé :")
    print(final_filepath)


def load_models():

    filenames = {
        "Pixels + KNN": "pixels_plus_knn.joblib",
        "Pixels + SVM": "pixels_plus_svm.joblib",
        "HOG + KNN": "hog_plus_knn.joblib",
        "HOG + SVM": "hog_plus_svm.joblib"
    }

    models = {}

    for name, filename in filenames.items():

        filepath = MODELS_DIR / filename

        if not filepath.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {filepath}"
            )

        models[name] = joblib.load(filepath)

    return models


def main():

    train_data, test_data = prepare_dataset()

    models = train_models(
        train_data["X_pixels"],
        train_data["X_hog"],
        train_data["y"]
    )

    save_models(models)

    print("\nTous les modèles ont été entraînés et sauvegardés.")


if __name__ == "__main__":
    main()
