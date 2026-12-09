# Cell 1
def quotient_rule_derivative(g_coeffs: list[float], h_coeffs: list[float], x: float) -> float:
    def eval_poly_and_deriv(coeffs: list[float], x_val: float) -> tuple[float, float]:
        val = 0.0
        deriv = 0.0
        for c in coeffs:
            deriv = deriv * x_val + val
            val = val * x_val + c
        return val, deriv

    g_x, g_prime_x = eval_poly_and_deriv(g_coeffs, x)
    h_x, h_prime_x = eval_poly_and_deriv(h_coeffs, x)

    return (g_prime_x * h_x - g_x * h_prime_x) / (h_x ** 2)