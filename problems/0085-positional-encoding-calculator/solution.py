# Cell 1
import numpy as np


def pos_encoding(position: int, d_model: int):
    if position == 0 or d_model <= 0:
        return -1
    pos = np.arange(position, dtype=np.float64)[:, None]      # (position, 1)
    i = np.arange(d_model)[None, :]                            # (1, d_model)
    angles = pos / np.power(10000, (2 * (i // 2)) / d_model)   # pair index = column // 2
    pe = np.where(i % 2 == 0, np.sin(angles), np.cos(angles))  # even -> sin, odd -> cos
    return np.float16(pe)