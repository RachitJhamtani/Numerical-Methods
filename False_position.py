"""
False Position (Regula Falsi) Method Implementation
"""

import numpy as np

def false_position(f, a, b, tol=1e-4, max_iter=5):
    """
    Find root using False Position Method.
    """
    iterations = []
    fa = f(a)
    fb = f(b)

    if fa * fb >= 0:
        return {
            'success': False,
            'root': None,
            'iterations': [],
            'message': 'f(a) and f(b) must have opposite signs'
        }

    c_prev = a
    for n in range(1, max_iter + 1):
        fa = f(a)
        fb = f(b)

        if abs(fb - fa) < 1e-14:
            return {
                'success': False,
                'root': c_prev,
                'iterations': iterations,
                'message': 'Division by zero encountered'
            }

        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)

        error = abs(b - a) if n == 1 else abs(c - c_prev)

        iterations.append({
            'Iteration': n,
            'x1': a,
            'f(x1)': fa,
            'x2': b,
            'f(x2)': fb,
            'x3': c,
            'f(x3)': fc,
            'Error': error
        })

        if abs(fc) < tol or error < tol:
            return {
                'success': True,
                'root': c,
                'iterations': iterations,
                'message': f'Root found after {n} iterations'
            }

        if fa * fc < 0:
            b = c
        else:
            a = c

        c_prev = c

    return {
        'success': False,
        'root': c,
        'iterations': iterations,
        'message': 'Maximum iterations reached'
    }


# ------------------------
# Run with your values
# ------------------------

f = lambda x: x - np.cos(x)
a = 0
b = 1.5708
tol = 1e-4
max_iter = 5

result = false_position(f, a, b, tol, max_iter)

# Print iteration table
for row in result['iterations']:
    print(row)

print("Root:", result['root'])
print("Message:", result['message'])