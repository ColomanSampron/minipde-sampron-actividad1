import numpy as np


def solve_numpy(A, b):
    """
    Resolver el sistema lineal A @ u = b usando NumPy.

    Parametros
    ----------
    A : numpy.ndarray
        matriz de coeficientes cuadrada.

    b : numpy.ndarray
        Vector del lado derecho.

    Devuelve
    -------
    u : numpy.ndarray
        Solución del sistema lineal.
    """

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    # Validar las dimensiones de A
    if A.ndim != 2:
        raise ValueError("A debe ser una matriz bidimensional.")

    rows, cols = A.shape

    if rows != cols:
        raise ValueError("A debe ser una matriz cuadrada.")

    # Validar las dimensiones de b
    if b.ndim != 1:
        raise ValueError("b debe ser un vector de una dimensión.")

    if len(b) != rows:
        raise ValueError("Dimensiones incompatibles entre A y b.")

    # Validar que A y b contengan valores finitos
    if not np.all(np.isfinite(A)):
        raise ValueError("A debe contener valores finitos.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b debe contener valores finitos.")

    # Resolver el sistema lineal
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "El sistema lineal no pudo ser resuelto."
        ) from error

    return u

def solve_gauss_seidel(A, b, tol=1e-10, max_iter=100000):
    """
    Resuelve A @ u = b usando el método iterativo de Gauss-Seidel.

    Parametros
    ----------
    A : numpy.ndarray
        Matriz de coeficientes cuadrada.

    b : numpy.ndarray
        Vector del lado derecho.

    tol : float
        Tolerancia relativa del residuo.

    max_iter : int
        Número máximo de iteraciones.

    Devuelve
    -------
    u : numpy.ndarray
        Solución numérica aproximada.

    iterations : int
        Numero de iteraciones realizadas.

    residual : float
        Residuo relativo final.
    """

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    # Validar dimensiones y tipos de A y b
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A debe ser una matriz cuadrada.")

    N = A.shape[0]

    if b.ndim != 1 or len(b) != N:
        raise ValueError("Dimensiones incompatibles.")

    if not np.all(np.isfinite(A)):
        raise ValueError("A debe contener valores finitos.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b debe contener valores finitos.")

    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Tolerancia debe ser positiva y finita.")

    if isinstance(max_iter, bool) or not isinstance(
        max_iter, (int, np.integer)
    ) or max_iter <= 0:
        raise ValueError("max_iter debe ser un entero positivo.")

    # Comprobar elementos diagonales no nulos
    diagonal = np.diag(A)

    if np.any(diagonal == 0):
        raise ValueError("Elemento diagonal cero detectado.")

    # Aproximación inicial
    u = np.zeros(N)

    # Normalización del residuo para el criterio de convergencia
    b_norm = max(1.0, np.linalg.norm(b, ord=np.inf))

    # Iteración de Gauss-Seidel
    for iteration in range(1, max_iter + 1):

        for i in range(N):

            sum_left = np.dot(A[i, :i], u[:i])

            sum_right = np.dot(A[i, i+1:], u[i+1:])

            u[i] = (
                b[i] - sum_left - sum_right
            ) / A[i, i]

        # Calcular el residuo relativo
        residual = np.linalg.norm(
            A @ u - b, ord=np.inf
        ) / b_norm

        if not np.isfinite(residual):
            raise RuntimeError(
                "Gauss-Seidel produjo un residuo no finito. "
            )

        # Criterio de convergencia
        if residual < tol:
            return u, iteration, residual

    raise RuntimeError(
        f"Gauss-Seidel no convergió después de {max_iter} iteraciones. "
        f"Residuo relativo final: {residual:.3e}"
    )