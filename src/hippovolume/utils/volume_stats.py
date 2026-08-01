"""
Contains various functions for computing statistics over 3D volumes
"""
import numpy as np

def Dice3d(a, b):
    """
    This will compute the Dice Similarity coefficient for two 3-dimensional volumes
    Volumes are expected to be of the same size. We are expecting binary masks -
    0's are treated as background and anything else is counted as data

    Arguments:
        a {Numpy array} -- 3D array with first volume
        b {Numpy array} -- 3D array with second volume

    Returns:
        float
    """
    if len(a.shape) != 3 or len(b.shape) != 3:
        raise Exception(f"Expecting 3 dimensional inputs, got {a.shape} and {b.shape}")

    if a.shape != b.shape:
        raise Exception(f"Expecting inputs of the same shape, got {a.shape} and {b.shape}")

    # TASK: Write implementation of Dice3D. If you completed exercises in the lessons
    # you should already have it.
    intersection = np.sum((a > 0) * (b > 0))
    volumes = np.sum(a > 0) + np.sum(b > 0)

    if volumes == 0:
        return -1

    return 2.0 * float(intersection) / float(volumes)

def Jaccard3d(a, b):
    """
    This will compute the Jaccard Similarity coefficient for two 3-dimensional volumes
    Volumes are expected to be of the same size. We are expecting binary masks - 
    0's are treated as background and anything else is counted as data

    Arguments:
        a {Numpy array} -- 3D array with first volume
        b {Numpy array} -- 3D array with second volume

    Returns:
        float
    """
    if len(a.shape) != 3 or len(b.shape) != 3:
        raise Exception(f"Expecting 3 dimensional inputs, got {a.shape} and {b.shape}")

    if a.shape != b.shape:
        raise Exception(f"Expecting inputs of the same shape, got {a.shape} and {b.shape}")

    # TASK: Write implementation of Jaccard similarity coefficient. Please do not use 
    # the Dice3D function from above to do the computation ;)
    intersection = np.sum((a > 0) * (b > 0))
    union = np.sum(a > 0) + np.sum(b > 0) - intersection

    if union == 0:
        return -1

    return float(intersection) / float(union)


def Sensitivity3d(pred, gt):
    """Computes 3D foreground sensitivity (recall): TP / (TP + FN)."""
    p = pred > 0
    g = gt > 0
    tp = np.sum(p & g)
    fn = np.sum((~p) & g)
    return float(tp) / float(tp + fn) if (tp + fn) > 0 else -1.0


def Specificity3d(pred, gt):
    """Computes 3D foreground specificity: TN / (TN + FP)."""
    p = pred > 0
    g = gt > 0
    tn = np.sum((~p) & (~g))
    fp = np.sum(p & (~g))
    return float(tn) / float(tn + fp) if (tn + fp) > 0 else -1.0


def DiceClass3d(a, b, cls):
    """Computes 3D Dice Similarity Coefficient for a specific class label."""
    intersection = np.sum((a == cls) & (b == cls))
    volumes = np.sum(a == cls) + np.sum(b == cls)
    return 2.0 * float(intersection) / float(volumes) if volumes > 0 else -1.0