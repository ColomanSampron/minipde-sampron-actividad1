import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

from minipde.mesh import create_uniform_mesh
from models.diffusion_stationary import StationaryDiffusionProblem
from minipde.operators import assemble_system
from minipde.linear_solvers import solve_numpy, solve_gauss_seidel


def conductivity(x):
    return 1.0 + x


def source(x):
    return (
        -10.0
        - 5.0 * np.pi * np.cos(np.pi * x)
        + 5.0 * np.pi**2 * (1.0 + x) * np.sin(np.pi * x)
    )


def exact_solution(x):
    return 20.0 + 10.0 * x + 5.0 * np.sin(np.pi * x)


def convergence_study(
    problem,
    exact_solution,
    mesh_sizes=[21, 41, 81, 161]
):
    """
    Hace un estudio de refinamiento de malla 
    para el problema de difusión estacionaria.
    """

    results = []

    for N in mesh_sizes:

        # Genera malla uniforme
        x, interfaces, dx = create_uniform_mesh(
            problem.L, N
        )

        # Monta el sistema lineal completo
        A, b = assemble_system(
            problem, x, interfaces, dx
        )

        # Resuelve el sistema lineal usando NumPy
        u_numerical = solve_numpy(A, b)

        # Solución exacta
        u_exact = exact_solution(x)

        # Error vector
        error = u_numerical - u_exact

        # Norma infinita del error
        error_inf = np.linalg.norm(
            error, ord=np.inf
        )

        # Norma L2 del error (aproximada usando la regla del trapecio)
        error_l2 = np.sqrt(
            dx * (
                0.5 * error[0]**2
                + np.sum(error[1:-1]**2)
                + 0.5 * error[-1]**2
            )
        )

        # Residuo algebráico
        residual = np.linalg.norm(
            A @ u_numerical - b
        )

        # Balance de energía global
        balance = compute_energy_balance(
            problem,
            x,
            interfaces,
            dx,
            u_numerical
        )

        balance_error = abs(balance["balance_error"])

        results.append({
            "N": N,
            "dx": dx,
            "error_inf": error_inf,
            "error_l2": error_l2,
            "residual": residual,
            "balance": balance_error
        })

    # Calcular ordenes de convergencia observados
    for i, result in enumerate(results):

        if i == 0:
            result["order_inf"] = float("nan")
            result["order_l2"] = float("nan")
            continue

        previous = results[i - 1]

        result["order_inf"] = np.log(
            previous["error_inf"] / result["error_inf"]
        ) / np.log(
            previous["dx"] / result["dx"]
        )

        result["order_l2"] = np.log(
            previous["error_l2"] / result["error_l2"]
        ) / np.log(
            previous["dx"] / result["dx"]
        )

    return results

def print_convergence_results(results):

    print("\nESTUDIO DE CONVERGENCIA")
    print("-" * 115)

    print(
        f"{'N':>5} "
        f"{'dx':>12} "
        f"{'Error Inf':>14} "
        f"{'Error L2':>14} "
        f"{'Order Inf':>12} "
        f"{'Order L2':>12} "
        f"{'Residual':>14} "
        f"{'Balance':>14}"
    )

    for result in results:

        print(
            f"{result['N']:5d} "
            f"{result['dx']:12.6f} "
            f"{result['error_inf']:14.6e} "
            f"{result['error_l2']:14.6e} "
            f"{result['order_inf']:12.4f} "
            f"{result['order_l2']:12.4f} "
            f"{result['residual']:14.6e} "
            f"{result['balance']:14.6e}"
        )

def plot_convergence(
    results,
    filename="convergence.png",
    title="Estudio de refinamiento de malla"
):

    dx_values = np.array([
        result["dx"] for result in results
    ])

    errors_inf = np.array([
        result["error_inf"] for result in results
    ])

    errors_l2 = np.array([
        result["error_l2"] for result in results
    ])

    # Second-order reference
    reference = (
        errors_inf[0]
        * (dx_values / dx_values[0])**2
    )

    plt.figure(figsize=(8, 6))

    plt.loglog(
        dx_values,
        errors_inf,
        "o-",
        label="Norma infinita"
    )

    plt.loglog(
        dx_values,
        errors_l2,
        "s-",
        label="Norma L2 discreta"
    )

    plt.loglog(
        dx_values,
        reference,
        "--",
        label="Referencia de segundo orden (h²)"
    )

    plt.xlabel("Espaciado de malla h (m)")
    plt.ylabel("Error de temperatura (°C)")
    plt.title(title)

    plt.grid(True, which="both", linestyle=":")
    plt.legend()

    plt.tight_layout()

    # Save figure
    project_root = Path(__file__).resolve().parents[1]
    figures_dir = project_root / "figures"
    figures_dir.mkdir(exist_ok=True)

    plt.savefig(
        figures_dir / filename,
        dpi=300
    )

    plt.close()

def save_convergence_results(
    results,
    filename="convergence.csv"
):

    project_root = Path(__file__).resolve().parents[1]

    output_dir = project_root / "reports"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / filename

    fieldnames = [
        "N",
        "dx",
        "error_inf",
        "error_l2",
        "order_inf",
        "order_l2",
        "residual",
        "balance"
    ]

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

def compute_energy_balance(problem, x, interfaces, dx, u_numerical):
    """
    Compute the conservative global energy balance.

    The expected identity is:

        F_right - F_left = Q_total

    Returns
    -------
    dict
        Boundary fluxes, integrated source and balance error.
    """

    # Conductivity at the first interface
    k_first = float(
        problem.evaluate_conductivity(interfaces[0])
    )

    # Numerical flux at the first interface
    F_first = -k_first * (
        u_numerical[1] - u_numerical[0]
    ) / dx

    # Source contribution from the first half-cell
    Q_left = (dx / 2.0) * float(
        problem.evaluate_source(dx / 4.0)
    )

    # Reconstruct left boundary flux
    F_left = F_first - Q_left

    # Right boundary flux from Robin
    F_right = problem.h_robin * (
        u_numerical[-1] - problem.u_infinity
    )

    # Sources at interior nodes
    q_interior = problem.evaluate_source(x[1:-1])

    Q_interior = dx * np.sum(q_interior)

    # Source contribution from the last half-cell
    Q_right = (dx / 2.0) * float(
        problem.evaluate_source(problem.L - dx / 4.0)
    )

    # Total discrete source
    Q_total = Q_left + Q_interior + Q_right

    # Global discrete balance
    balance_error = F_right - F_left - Q_total

    # Relative balance error
    relative_error = abs(balance_error) / max(
        1.0,
        abs(F_right),
        abs(F_left),
        abs(Q_total)
    )

    return {
        "F_left": F_left,
        "F_right": F_right,
        "Q_total": Q_total,
        "balance_error": balance_error,
        "relative_error": relative_error
    }


def physical_case():
    """
    Resuelve un problema de conducción de calor en estado estacionario
    con conductividad variable y convección.
    """

    # Parámetros del problema
    L = 0.1
    u_left = 80.0
    u_infinity = 20.0
    h_robin = 20.0

    # Conductividad variable
    def conductivity(x):
        return 10.0 + 5.0 * x / L

    # Sin generación de calor interna
    def source(x):
        return np.zeros_like(x, dtype=float)

    # Definir el problema de difusión estacionaria
    problem = StationaryDiffusionProblem(
        L=L,
        conductivity=conductivity,
        source=source,
        u_left=u_left,
        h_robin=h_robin,
        u_infinity=u_infinity
    )

    # Flujo de calor de referencia usando la solución analítica
    R_conduction = (L / 5.0) * np.log(1.5)

    F_exact = (u_left - u_infinity) / (
        R_conduction + 1.0 / h_robin
    )

    # Temperatura exacta en función de la posición
    def physical_exact_solution(x):
        return (
            u_left
            - F_exact * (L / 5.0)
            * np.log(1.0 + x / (2.0 * L))
        )

    # Estudio de convergencia para el caso físico
    physical_results = convergence_study(
        problem,
        physical_exact_solution,
        mesh_sizes=[21, 41, 81, 161]
    )

    print("\nCASO FÍSICO - ESTUDIO DE CONVERGENCIA")

    print_convergence_results(physical_results)

    # Guardar resultados en CSV
    save_convergence_results(
        physical_results,
        filename="physical_convergence.csv"
    )

    # Generar gráfico de convergencia log-log
    plot_convergence(
        physical_results,
        filename="physical_convergence.png",
        title="Physical case convergence"
    )

    # Generar malla
    N = 81

    x, interfaces, dx = create_uniform_mesh(
        problem.L, N
    )

    u_exact = physical_exact_solution(x)


    # Montar el sistema lineal completo
    A, b = assemble_system(
        problem,
        x,
        interfaces,
        dx
    )

    # Resolver usando NumPy
    u_numerical = solve_numpy(A, b)

    # Resolver usando Gauss-Seidel
    u_gs, iterations_gs, residual_gs = solve_gauss_seidel(
        A,
        b,
        tol=1e-10,
        max_iter=100000
    )

    # Diferencia entre las soluciones de ambos métodos
    difference = np.linalg.norm(
        u_numerical - u_gs,
        ord=np.inf
    )

    print("\nCOMPARACIÓN DE AMBOS MÉTODOS")
    print("-------------------------")

    print("Iteraciones de Gauss-Seidel:", iterations_gs)
    print("Residuo relativo de Gauss-Seidel:", residual_gs)
    print("Diferencia entre solvers:", difference)

    # Calcular el flujo de calor en la frontera derecha usando la condición de Robin
    F_numpy = problem.h_robin * (
        u_numerical[-1] - problem.u_infinity
    )

    F_gs = problem.h_robin * (
        u_gs[-1] - problem.u_infinity
    )

    print("\nCOMPARACIÓN DE FLUJOS DE CALOR")
    print("-------------------------")

    print("Flujo de calor NumPy:", F_numpy)
    print("Flujo de calor Gauss-Seidel:", F_gs)
    print("Diferencia de flujo:", abs(F_numpy - F_gs))

    print("\nCASO FÍSICO")
    print("-------------------------")
    print("Numero de nodos:", N)
    print("Temperatura izquierda:", u_numerical[0])
    print("Temperatura derecha:", u_numerical[-1])
    print("Flujo de calor en la frontera derecha:", F_numpy)


    # Error
    error_inf = np.linalg.norm(
        u_numerical - u_exact,
        ord=np.inf
    )

    print("Flujo de calor exacto:", F_exact)
    print("Error en la norma infinita:", error_inf)

    # Balance de energía global
    balance = compute_energy_balance(
        problem,
        x,
        interfaces,
        dx,
        u_numerical
    )

    print("Error de balance discreto:", balance["balance_error"])

    # Plot
    project_root = Path(__file__).resolve().parents[1]
    figures_dir = project_root / "figures"
    figures_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 5))

    plt.plot(
        x,
        u_numerical,
        "o-",
        markersize=3,
        label="Solución numérica"
    )

    plt.plot(
        x,
        u_exact,
        "--",
        label="Solución analítica"
    )

    plt.xlabel("Posición x (m)")
    plt.ylabel("Temperatura (°C)")
    plt.title("Conducción de calor en estado estacionario con conductividad variable")

    plt.grid(True, linestyle=":")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figures_dir / "physical_case.png",
        dpi=300
    )

    plt.close()


def main():

    problem = StationaryDiffusionProblem(
        L=1.0,
        conductivity=conductivity,
        source=source,
        u_left=20.0,
        h_robin=2.0,
        u_infinity=40.0 - 5.0 * np.pi,
    )

    # Convergence study
    results = convergence_study(
        problem,
        exact_solution
    )

    # Display results
    print_convergence_results(results)

    # Save numerical table
    save_convergence_results(results)

    # Generate convergence plot
    plot_convergence(results)

    x, interfaces, dx = create_uniform_mesh(problem.L, 21)
    # Monta el sistema lineal completo
    A, b = assemble_system(
        problem,
        x,
        interfaces,
        dx
    )

    # Solve using NumPy
    u_numpy = solve_numpy(A, b)

    # Solve using Gauss-Seidel
    u_gs, iterations, residual_gs = solve_gauss_seidel(
        A,
        b,
        tol=1e-10
    )

    # Compare both methods
    difference = np.linalg.norm(
        u_numpy - u_gs,
        ord=np.inf
    )

    print("\nNumPy solution:")
    print(u_numpy)

    print("\nGauss-Seidel solution:")
    print(u_gs)

    print("\nGauss-Seidel iterations:")
    print(iterations)

    print("\nGauss-Seidel relative residual:")
    print(residual_gs)

    print("\nDifference between solvers:")
    print(difference)

    # Compute global energy balance
    balance = compute_energy_balance(
        problem,
        x,
        interfaces,
        dx,
        u_gs
    )

    print("\nBALANCE DE ENERGÍA GLOBAL")
    print("-----------------------------")

    print("Flujo izquierdo:", balance["F_left"])
    print("Flujo derecho:", balance["F_right"])
    print("Fuente total:", balance["Q_total"])
    print("Error en el balance:", balance["balance_error"])
    print("Error relativo:", balance["relative_error"])

    # Caso físico
    physical_case()


if __name__ == "__main__":
    main()