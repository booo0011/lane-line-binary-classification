"""Horizontal-flip augmentation for the enhanced training phase.

Mirrors the Final_Enhanced training logic from the notebook:
  - Random horizontal flip (p=0.5)
  - Lane label is preserved under flip (IN/OUT doesn't change)
"""

import random

import cv2


def apply_horizontal_flip_with_relabel(image_rgb, label, polygon=None,
                                        img_width=1280, flip_prob=0.5):
    """Flip the image horizontally and recompute the label if a polygon is provided.

    Must be called *before* resize so coordinates match the raw polygon.

    Parameters
    ----------
    image_rgb : np.ndarray
        RGB image (H, W, 3).
    label : int
        Original label (0 or 1).
    polygon : np.ndarray or None
        Lane polygon vertices (N, 2).
    img_width : int
        Image width in pixels.
    flip_prob : float
        Probability of applying the flip.

    Returns
    -------
    image, label
    """
    if random.random() >= flip_prob:
        return image_rgb, label

    flipped_image = cv2.flip(image_rgb, 1)

    if polygon is not None:
        flipped_polygon = polygon.copy()
        flipped_polygon[:, 0] = img_width - 1 - polygon[:, 0]
        ego_x = img_width // 2
        ego_y = int(flipped_polygon[:, 1].max())
        result = cv2.pointPolygonTest(
            flipped_polygon, (float(ego_x), float(ego_y)),
            measureDist=False)
        new_label = 1 if result >= 0 else 0
    else:
        new_label = label

    return flipped_image, new_label
