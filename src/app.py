
import cv2
import joblib
import time
import numpy as np

from pathlib import Path
from collections import deque, Counter

from preprocessing import (
    extract_roi,
    calibrate_background,
    process_frame
)

from features import extract_hog


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"

GESTURES = {
    "fist": "PAUSE",
    "one_finger": "SELECT",
    "two_fingers": "NEXT",
    "open_hand": "PLAY",
    "thumbs_up": "VALIDATE"
}

WINDOW_SIZE = 5
MIN_VOTES = 3

# Nombre de frames sans main avant de réarmer
MAX_MISSING_FRAMES = 10

prediction_history = deque(maxlen=WINDOW_SIZE)

background = None

last_command = None
missing_frames = 0

previous_time = time.time()

# Informations de reconnaissance
raw_prediction = "En attente"
stable_prediction = "Aucun geste"


# ==================================================
# 2. CHARGEMENT DU MEILLEUR MODELE
# ==================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modèle introuvable : {MODEL_PATH}\n"
        "Lance d'abord : python src/train.py"
    )

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
feature_type = saved_data["feature_type"]

if feature_type != "hog":
    raise ValueError(
        "Le modèle final doit utiliser HOG."
    )

print("======================================")
print("       HAND GESTURE RECOGNITION")
print("======================================")
print("Modèle chargé :", "HOG + SVM")
print("Caractéristiques :", feature_type)
print("Nombre de classes :", len(model.classes_))
print("Classes :", model.classes_)
print("======================================")


# ==================================================
# 3. INITIALISATION WEBCAM
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Impossible d'ouvrir la webcam."
    )

print("\nCommandes :")
print("B : calibrer le background avec une ROI vide")
print("Q : quitter")


# ==================================================
# 4. BOUCLE PRINCIPALE
# ==================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Erreur de lecture webcam.")
            break

        # IMPORTANT :
        # Pas de cv2.flip(), comme dans collect_data.py

        # Traitement complet
        result = process_frame(frame, background)

        roi = result["roi"]
        contour_image = result["contour_image"]

        gesture_text = "Aucune main"
        command_text = "En attente"

        # ==================================================
        # 5. DETECTION ET CLASSIFICATION
        # ==================================================

        if background is not None and result["hand_detected"]:

            missing_frames = 0

            normalized = result["normalized"]

            if normalized is not None:

                # Extraction HOG
                features = extract_hog(normalized)

                # Vérification de la dimension
                features = np.asarray(
                    features,
                    dtype=np.float64
                ).reshape(1, -1)

                # Prédiction avec HOG + SVM
                prediction = model.predict(features)[0]

                raw_prediction = str(prediction)

                # Ajouter à l'historique
                prediction_history.append(raw_prediction)

                # Attendre cinq prédictions
                if len(prediction_history) == WINDOW_SIZE:

                    counts = Counter(prediction_history)

                    most_common_gesture, votes = (
                        counts.most_common(1)[0]
                    )

                    if votes >= MIN_VOTES:

                        stable_prediction = most_common_gesture

                        gesture_text = most_common_gesture

                        command_text = GESTURES.get(
                            most_common_gesture,
                            "Commande inconnue"
                        )

                        # Une seule exécution par geste
                        if most_common_gesture != last_command:

                            print(
                                f"Geste confirmé : "
                                f"{most_common_gesture}"
                                f" -> {command_text}"
                            )

                            last_command = most_common_gesture

                    else:

                        gesture_text = "Geste instable"

                else:

                    gesture_text = "Stabilisation..."

        else:

            # La main n'est plus détectée
            missing_frames += 1

            raw_prediction = "Aucune main"

            prediction_history.clear()

            stable_prediction = "Aucun geste"

            if missing_frames >= MAX_MISSING_FRAMES:

                # Réarmer après une disparition réelle
                last_command = None

        # ==================================================
        # 6. CALCUL FPS
        # ==================================================

        current_time = time.time()

        elapsed = current_time - previous_time

        fps = 1 / elapsed if elapsed > 0 else 0

        previous_time = current_time

        # ==================================================
        # 7. AFFICHAGE WEBCAM
        # ==================================================

        cv2.putText(
            frame,
            f"Geste : {gesture_text}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Commande : {command_text}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS : {fps:.1f}",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Modele : HOG + SVM",
            (15, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # ==================================================
        # 8. AFFICHAGE ROI
        # ==================================================

        x, y, w, h = result["roi_coordinates"]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        # ==================================================
        # 9. AFFICHAGE DES FENETRES
        # ==================================================

        cv2.imshow(
            "Webcam - Hand Gesture Recognition",
            frame
        )

        cv2.imshow(
            "ROI",
            roi
        )

        cv2.imshow(
            "Contour",
            contour_image
        )

        if result["mask"] is not None:

            cv2.imshow(
                "Segmentation",
                result["mask"]
            )

        if result["closing"] is not None:

            cv2.imshow(
                "Morphologie",
                result["closing"]
            )

        if result["normalized"] is not None:

            cv2.imshow(
                "Image normalisee 64x64",
                result["normalized"]
            )

        # ==================================================
        # 10. GESTION DES TOUCHES
        # ==================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("b") or key == ord("B"):

            # La ROI doit être vide
            background = calibrate_background(roi)

            prediction_history.clear()

            last_command = None
            missing_frames = 0

            raw_prediction = "En attente"
            stable_prediction = "Aucun geste"

            print("\nBackground calibre avec succes.")

        elif key == ord("q") or key == ord("Q"):

            print("\nFermeture de l'application.")
            break


finally:

    # ==================================================
    # 11. LIBERATION DES RESSOURCES
    # ==================================================

    cap.release()

    cv2.destroyAllWindows()

    print("Webcam liberee.")
    print("Application terminee.")
