"""Gate sharpness schedule: geometric increase over the epochs."""


def beta_at(epoch, n_epochs, start, end):
    """Sharpness used during `epoch` (0-based).

    The first epoch uses `start`, the last uses `end`.
    """
    if n_epochs == 1:
        return float(end)
    fraction = epoch / (n_epochs - 1)
    return float(start * (end / start) ** fraction)
