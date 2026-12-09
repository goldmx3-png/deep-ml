# Cell 1
import numpy as np


def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.

    Args:
        gradient: A list representing the gradient vector

    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    vec = np.asarray(gradient, dtype=float)
    magnitude = float(np.linalg.norm(vec))

    if magnitude == 0.0:
        zeros = np.zeros_like(vec, dtype=float)
        return {
            "magnitude": 0.0,
            "direction": zeros.tolist(),
            "descent_direction": zeros.tolist(),
        }

    direction = vec / magnitude
    descent_direction = -direction

    return {
        "magnitude": magnitude,
        "direction": direction.tolist(),
        "descent_direction": descent_direction.tolist(),
    }