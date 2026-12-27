
import cv2
import numpy as np
from pathlib import Path
from collections import Counter

from features import extract_pixels, extract_hog


# Chemin absolu du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"

TRAIN_PARTICIPANTS = [
    "participant_01",
    "participant_02"
]

TEST_PARTICIPANTS = [
    "participant_03"
]

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


def load_participant_data(participants):

    images = []
    X_pixels = []
    X_hog = []
    labels = []

    for participant in participants:

        for gesture in GESTURES:

            folder = DATASET_DIR / participant / gesture

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Dossier introuvable : {folder}"
                )

            for image_path in sorted(folder.iterdir()):

                if image_path.suffix.lower() not in [
                    ".png", ".jpg", ".jpeg", ".bmp"
                ]:
                    continue

                image = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if image is None:
                    print(f"Image illisible : {image_path}")
                    continue

                if image.shape != (64, 64):
                    print(f"Image ignorée : {image_path}")
                    continue

                # Extraction des caractéristiques
                pixels = extract_pixels(image)
                hog_features = extract_hog(image)

                images.append(image)
                X_pixels.append(pixels)
                X_hog.append(hog_features)
                labels.append(gesture)

    if len(images) == 0:
        raise ValueError("Aucune image valide trouvée.")

    return {
        "images": np.array(images),
        "X_pixels": np.array(X_pixels),
        "X_hog": np.array(X_hog),
        "y": np.array(labels)
    }


def prepare_dataset():

    print("Chargement des données d'entraînement...")

    train_data = load_participant_data(
        TRAIN_PARTICIPANTS
    )

    print("Chargement des données de test...")

    test_data = load_participant_data(
        TEST_PARTICIPANTS
    )

    # Vérification des minimums demandés
    if len(train_data["y"]) < 500:
        raise ValueError(
            "Il faut au minimum 500 images pour l'entraînement."
        )

    if len(test_data["y"]) < 250:
        raise ValueError(
            "Il faut au minimum 250 images pour le test."
        )

    print("\nDimensions des données :")

    print("Images train :", train_data["images"].shape)
    print("Pixels train :", train_data["X_pixels"].shape)
    print("HOG train :", train_data["X_hog"].shape)
    print("Labels train :", train_data["y"].shape)

    print("\nImages test :", test_data["images"].shape)
    print("Pixels test :", test_data["X_pixels"].shape)
    print("HOG test :", test_data["X_hog"].shape)
    print("Labels test :", test_data["y"].shape)

    print("\nRépartition des classes dans Train :")
    print(Counter(train_data["y"]))

    print("\nRépartition des classes dans Test :")
    print(Counter(test_data["y"]))

    return train_data, test_data


if __name__ == "__main__":
    prepare_dataset()
