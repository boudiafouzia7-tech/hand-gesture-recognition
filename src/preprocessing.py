
import cv2
import numpy as np


# ==========================================
# 1. PARAMETRES DU PRETRAITEMENT
# ==========================================

ROI_SIZE = 300
TARGET_SIZE = 64

BLUR_KERNEL = (5, 5)
THRESHOLD_VALUE = 30
MORPH_KERNEL_SIZE = (3, 3)
MIN_AREA = 1000


# ==========================================
# 2. EXTRACTION DE LA ROI
# ==========================================

def extract_roi(frame):

    height, width = frame.shape[:2]

    x = (width - ROI_SIZE) // 2
    y = (height - ROI_SIZE) // 2

    roi = frame[
        y:y + ROI_SIZE,
        x:x + ROI_SIZE
    ]

    return roi, (x, y, ROI_SIZE, ROI_SIZE)


# ==========================================
# 3. PRETRAITEMENT
# ==========================================

def preprocess_roi(roi):

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        BLUR_KERNEL,
        0
    )

    return blur


# ==========================================
# 4. CALIBRATION DU BACKGROUND
# ==========================================

def calibrate_background(roi):

    return preprocess_roi(roi).copy()


# ==========================================
# 5. SEGMENTATION ET MORPHOLOGIE
# ==========================================

def segment_hand(blur, background):

    diff = cv2.absdiff(
        blur,
        background
    )

    _, mask = cv2.threshold(
        diff,
        THRESHOLD_VALUE,
        255,
        cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        MORPH_KERNEL_SIZE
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

    return mask, closing


# ==========================================
# 6. NORMALISATION DE LA SILHOUETTE
# ==========================================

def normalize_hand(hand):

    h, w = hand.shape

    if w == 0 or h == 0:
        return None

    scale = min(
        TARGET_SIZE / w,
        TARGET_SIZE / h
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        hand,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    normalized = np.zeros(
        (TARGET_SIZE, TARGET_SIZE),
        dtype=np.uint8
    )

    x_offset = (TARGET_SIZE - new_w) // 2
    y_offset = (TARGET_SIZE - new_h) // 2

    normalized[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return normalized


# ==========================================
# 7. TRAITEMENT COMPLET D'UNE FRAME
# ==========================================

def process_frame(frame, background):

    roi, roi_coordinates = extract_roi(frame)

    blur = preprocess_roi(roi)

    contour_image = roi.copy()

    result = {
        "roi": roi,
        "blur": blur,
        "mask": None,
        "closing": None,
        "contour_image": contour_image,
        "normalized": None,
        "hand_detected": False,
        "area": 0,
        "contour": None,
        "roi_coordinates": roi_coordinates
    }

    # Aucune segmentation avant calibration
    if background is None:
        return result

    # Segmentation
    mask, closing = segment_hand(
        blur,
        background
    )

    result["mask"] = mask
    result["closing"] = closing

    # Extraction des contours
    contours, _ = cv2.findContours(
        closing,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return result

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest_contour)

    result["area"] = area

    if area <= MIN_AREA:
        return result

    # Contour valide
    result["hand_detected"] = True
    result["contour"] = largest_contour

    cv2.drawContours(
        result["contour_image"],
        [largest_contour],
        -1,
        (0, 255, 0),
        2
    )

    # Extraction de la silhouette
    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    hand = closing[
        y:y + h,
        x:x + w
    ]

    # Normalisation 64x64
    normalized = normalize_hand(hand)

    result["normalized"] = normalized

    return result
