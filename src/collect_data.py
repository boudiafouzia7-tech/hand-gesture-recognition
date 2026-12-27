
import cv2
import numpy as np
import time
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03"
]

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

NUMBER_OF_SESSIONS = 1
IMAGES_PER_SESSION = 50

ROI_SIZE = 300
TARGET_SIZE = 64
MIN_AREA = 1000
THRESHOLD_VALUE = 30

CAPTURE_INTERVAL = 0.5

# Racine du projet
PROJECT_PATH = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_PATH / "dataset"

# ==================================================
# 2. CREATION DES TACHES
# ==================================================

tasks = []

for participant in PARTICIPANTS:
    for session in range(1, NUMBER_OF_SESSIONS + 1):
        for gesture in GESTURES:
            tasks.append((participant, session, gesture))

print("======================================")
print("       HAND GESTURE DATASET")
print("======================================")
print("Participants :", len(PARTICIPANTS))
print("Gestures :", len(GESTURES))
print("Sessions :", NUMBER_OF_SESSIONS)
print("Images par geste :", IMAGES_PER_SESSION)
print("Total attendu : 750 images")
print("======================================")

# ==================================================
# 3. INITIALISATION WEBCAM
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam")
    exit()

background = None
quit_requested = False
previous_session = None

# ==================================================
# 4. PARCOURS DES TACHES
# ==================================================

for task_number, (participant, session, gesture) in enumerate(tasks):

    # Dossier du geste
    gesture_path = (
        DATASET_PATH / participant / gesture
    )

    gesture_path.mkdir(parents=True, exist_ok=True)

    # Nom des fichiers pour cette session
    session_prefix = f"session_{session:02d}_image_"

    # Compter les images déjà sauvegardées
    existing_images = list(
        gesture_path.glob(f"{session_prefix}*.png")
    )

    image_count = len(existing_images)

    # Si cette session de ce geste est déjà terminée
    if image_count >= IMAGES_PER_SESSION:
        print(f"[SKIP] {participant} - {gesture} - Session {session}")
        continue

    # Nouvelle session ou nouveau participant :
    # recalibrer le background
    current_session = (participant, session)

    if current_session != previous_session:
        background = None
        previous_session = current_session

    recording = False
    last_capture_time = 0

    print("\n======================================")
    print("Participant :", participant)
    print("Session :", session)
    print("Gesture :", gesture)
    print(f"Images : {image_count}/{IMAGES_PER_SESSION}")
    print("======================================")

    print("1. Vider la ROI.")
    print("2. Appuyer sur B pour calibrer.")
    print("3. Presenter le geste demande.")
    print("4. Appuyer sur R pour commencer.")

    # ==================================================
    # 5. COLLECTE DU GESTE ACTUEL
    # ==================================================

    while image_count < IMAGES_PER_SESSION:

        ret, frame = cap.read()

        if not ret:
            print("Erreur de lecture webcam.")
            quit_requested = True
            break

        height, width, _ = frame.shape

        # --------------------------------------------------
        # ROI
        # --------------------------------------------------

        x = (width - ROI_SIZE) // 2
        y = (height - ROI_SIZE) // 2

        roi = frame[y:y + ROI_SIZE, x:x + ROI_SIZE]

        # --------------------------------------------------
        # PREPROCESSING
        # --------------------------------------------------

        gray = cv2.cvtColor(
            roi, cv2.COLOR_BGR2GRAY
        )

        blur = cv2.GaussianBlur(
            gray, (5, 5), 0
        )

        # --------------------------------------------------
        # INITIALISATION
        # --------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        hand_detected = False
        normalized = None
        contour_image = roi.copy()

        # --------------------------------------------------
        # CALIBRATION
        # --------------------------------------------------

        if key == ord('b'):

            background = blur.copy()
            recording = False

            print("Background calibre !")
            print("Presenter votre main puis appuyer sur R.")

        # --------------------------------------------------
        # SEGMENTATION
        # --------------------------------------------------

        if background is not None:

            diff = cv2.absdiff(
                blur, background
            )

            _, mask = cv2.threshold(
                diff,
                THRESHOLD_VALUE,
                255,
                cv2.THRESH_BINARY
            )

            # --------------------------------------------------
            # MORPHOLOGIE
            # --------------------------------------------------

            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (3, 3)
            )

            opening = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            closing = cv2.morphologyEx(
                opening,
                cv2.MORPH_CLOSE,
                kernel
            )

            # --------------------------------------------------
            # EXTRACTION DES CONTOURS
            # --------------------------------------------------

            contours, _ = cv2.findContours(
                closing,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if len(contours) > 0:

                largest_contour = max(
                    contours,
                    key=cv2.contourArea
                )

                area = cv2.contourArea(
                    largest_contour
                )

                # Vérifier la présence d'un objet suffisamment grand
                if area > MIN_AREA:

                    hand_detected = True

                    cv2.drawContours(
                        contour_image,
                        [largest_contour],
                        -1,
                        (0, 255, 0),
                        2
                    )

                    # --------------------------------------------------
                    # EXTRACTION SILHOUETTE
                    # --------------------------------------------------

                    x_hand, y_hand, w_hand, h_hand = (
                        cv2.boundingRect(largest_contour)
                    )

                    hand = closing[
                        y_hand:y_hand + h_hand,
                        x_hand:x_hand + w_hand
                    ]

                    # --------------------------------------------------
                    # NORMALISATION 64x64
                    # --------------------------------------------------

                    scale = min(
                        TARGET_SIZE / w_hand,
                        TARGET_SIZE / h_hand
                    )

                    new_w = max(
                        1, int(w_hand * scale)
                    )

                    new_h = max(
                        1, int(h_hand * scale)
                    )

                    resized_hand = cv2.resize(
                        hand,
                        (new_w, new_h),
                        interpolation=cv2.INTER_NEAREST
                    )

                    normalized = np.zeros(
                        (TARGET_SIZE, TARGET_SIZE),
                        dtype=np.uint8
                    )

                    x_offset = (
                        TARGET_SIZE - new_w
                    ) // 2

                    y_offset = (
                        TARGET_SIZE - new_h
                    ) // 2

                    normalized[
                        y_offset:y_offset + new_h,
                        x_offset:x_offset + new_w
                    ] = resized_hand

        # --------------------------------------------------
        # COMMANDES
        # --------------------------------------------------

        if key == ord('r'):

            if background is None:
                print("Calibrer d'abord avec B.")

            elif image_count < IMAGES_PER_SESSION:
                recording = True
                last_capture_time = 0
                print("Collecte demarree !")

        elif key == ord('p'):

            recording = False
            print("Collecte en pause.")

        elif key == ord('q'):

            recording = False
            quit_requested = True
            print("Arret demande.")
            break

        # --------------------------------------------------
        # SAUVEGARDE AUTOMATIQUE
        # --------------------------------------------------

        if recording and hand_detected and normalized is not None:

            current_time = time.monotonic()

            if current_time - last_capture_time >= CAPTURE_INTERVAL:

                filename = (
                    f"{session_prefix}{image_count + 1:03d}.png"
                )

                image_path = gesture_path / filename

                success = cv2.imwrite(
                    str(image_path),
                    normalized
                )

                if success:

                    image_count += 1
                    last_capture_time = current_time

                    print(
                        f"Saved: {participant} | "
                        f"{gesture} | Session {session} | "
                        f"{image_count}/{IMAGES_PER_SESSION}"
                    )

        # --------------------------------------------------
        # AFFICHAGE
        # --------------------------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + ROI_SIZE, y + ROI_SIZE),
            (0, 255, 0),
            2
        )

        # Informations
        cv2.putText(
            frame,
            f"{participant} | Session {session}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {image_count}/{IMAGES_PER_SESSION}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        # Statut main
        if background is None:
            hand_status = "CALIBRATION REQUIRED"
        elif hand_detected:
            hand_status = "HAND DETECTED"
        else:
            hand_status = "NO HAND"

        cv2.putText(
            frame,
            hand_status,
            (15, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        record_status = (
            "RECORDING" if recording else "PAUSED"
        )

        cv2.putText(
            frame,
            record_status,
            (15, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if recording else (255, 255, 0),
            2
        )

        cv2.imshow("Data Collection", frame)

        if background is not None:
            cv2.imshow("Segmentation", mask)
            cv2.imshow("Hand Contour", contour_image)

        if normalized is not None:
            cv2.imshow("Normalized 64x64", normalized)

    # ==================================================
    # 6. FIN DU GESTE
    # ==================================================

    if quit_requested:
        break

    if image_count >= IMAGES_PER_SESSION:

        recording = False

        print("\n**************************************")
        print(f"{gesture} termine pour {participant}")
        print(f"Session {session} : 25/25 images")
        print("**************************************")

        print("Preparation du geste suivant...")

# ==================================================
# 7. FIN DE LA COLLECTE
# ==================================================

cap.release()
cv2.destroyAllWindows()

if not quit_requested:

    print("\n======================================")
    print("       DATASET COLLECTION TERMINE")
    print("======================================")
    print("Tous les participants sont traites.")
    print("Objectif : 750 images.")
    print("======================================")

else:

    print("\nCollecte interrompue.")
    print("Les images deja sauvegardees sont conservees.")
    print("Relancez le programme pour continuer.")
