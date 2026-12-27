
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from features import extract_pixels, extract_hog
from prepare_dataset import prepare_dataset
from train import load_models


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


def extract_features(image, feature_type):

    if feature_type == "pixels":
        return extract_pixels(image)

    elif feature_type == "hog":
        return extract_hog(image)

    else:
        raise ValueError(
            f"Type de caractéristiques inconnu : {feature_type}"
        )


def evaluate_models(models, images_test, y_test):

    results = {}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, info in models.items():

        print(f"\nÉvaluation : {name}")

        model = info["model"]
        feature_type = info["feature_type"]

        y_pred = []

        # Temps incluant extraction + prédiction
        start_time = time.perf_counter()

        for image in images_test:

            features = extract_features(
                image,
                feature_type
            )

            features = features.reshape(1, -1)

            prediction = model.predict(features)[0]

            y_pred.append(prediction)

        end_time = time.perf_counter()

        total_time = end_time - start_time

        average_time = total_time / len(images_test)

        # Calcul des métriques
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        matrix = confusion_matrix(
            y_test,
            y_pred,
            labels=GESTURES
        )

        results[name] = {
            "Accuracy": accuracy,
            "Precision macro": precision,
            "Recall macro": recall,
            "F1-score macro": f1,
            "Inference time total (s)": total_time,
            "Inference time per image (s)": average_time,
            "Confusion matrix": matrix
        }

        # Sauvegarde de la matrice de confusion
        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=GESTURES
        )

        fig, ax = plt.subplots(figsize=(9, 7))

        display.plot(
            ax=ax,
            cmap="Blues",
            xticks_rotation=45,
            values_format="d"
        )

        ax.set_title(f"Matrice de confusion - {name}")

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"confusion_matrix_{filename}.png",
            dpi=300
        )

        plt.close(fig)

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision macro : {precision:.4f}")
        print(f"Recall macro : {recall:.4f}")
        print(f"F1-score macro : {f1:.4f}")
        print(f"Temps moyen par image : {average_time:.6f} s")

    return results


def save_results(results):

    filepath = RESULTS_DIR / "comparison.csv"

    fieldnames = [
        "Model",
        "Accuracy",
        "Precision macro",
        "Recall macro",
        "F1-score macro",
        "Inference time total (s)",
        "Inference time per image (s)"
    ]

    with open(
        filepath,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for name, metrics in results.items():

            row = {
                "Model": name
            }

            for field in fieldnames[1:]:
                row[field] = metrics[field]

            writer.writerow(row)

    print(f"\nTableau comparatif sauvegardé : {filepath}")


def main():

    # Chargement du même ensemble de test
    train_data, test_data = prepare_dataset()

    # Chargement des modèles déjà entraînés
    models = load_models()

    results = evaluate_models(
        models,
        test_data["images"],
        test_data["y"]
    )

    save_results(results)

    print("\nÉvaluation terminée.")


if __name__ == "__main__":
    main()
