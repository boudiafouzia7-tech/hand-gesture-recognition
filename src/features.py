
import numpy as np
from skimage.feature import hog


# ==========================================
# 1. RAW PIXELS
# ==========================================

def extract_pixels(image):

    image = image.astype(np.float32) / 255.0

    features = image.flatten()

    return features


# ==========================================
# 2. HOG FEATURES
# ==========================================

def extract_hog(image, visualize=False):

    image = image.astype(np.uint8)

    result = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=visualize
    )

    if visualize:

        features, hog_image = result

        return features, hog_image

    return result
