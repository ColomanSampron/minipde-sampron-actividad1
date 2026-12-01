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


def convergence_study(problem, exact_solution):
    """
    Hace un estudio de refinamiento de malla 
    para el problema de difusión estacionaria.
    """

    mesh_sizes = [21, 41, 81, 161]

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

        results.append({
            "N": N,
            "dx": dx,
            "error_inf": error_inf,
            "error_l2": error_l2,
            "residual": residual,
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

    print("\nCONVERGENCE STUDY")
    print("-" * 100)

    print(
        f"{'N':>5} "
        f"{'dx':>12} "
        f"{'Error Inf':>14} "
        f"{'Error L2':>14} "
        f"{'Order Inf':>12} "
        f"{'Order L2':>12} "
        f"{'Residual':>14}"
    )

    for result in results:

        print(
            f"{result['N']:5d} "
            f"{result['dx']:12.6f} "
            f"{result['error_inf']:14.6e} "
            f"{result['error_l2']:14.6e} "
            f"{result['order_inf']:12.4f} "
            f"{result['order_l2']:12.4f} "
            f"{result['residual']:14.6e}"
        )

def plot_convergence(results):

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
        label="Infinity norm"
    )

    plt.loglog(
        dx_values,
        errors_l2,
        "s-",
        label="Discrete L2 norm"
    )

    plt.loglog(
        dx_values,
        reference,
        "--",
        label="Second-order reference (h²)"
    )

    plt.xlabel("Mesh spacing h")
    plt.ylabel("Numerical error")
    plt.title("Mesh refinement study")

    plt.grid(True, which="both", linestyle=":")
    plt.legend()

    plt.tight_layout()

    # Save figure
    project_root = Path(__file__).resolve().parents[1]
    figures_dir = project_root / "figures"
    figures_dir.mkdir(exist_ok=True)

    plt.savefig(
        figures_dir / "convergence.png",
        dpi=300
    )

    plt.close()

def save_convergence_results(results):

    project_root = Path(__file__).resolve().parents[1]

    output_dir = project_root / "reports"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "convergence.csv"

    fieldnames = [
        "N",
        "dx",
        "error_inf",
        "error_l2",
        "order_inf",
        "order_l2",
        "residual",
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

    x, interfaces, dx = create_uniform_mesh(problem.L, 5)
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
        u_numpy
    )

    print("\nGLOBAL ENERGY BALANCE")
    print("-----------------------------")

    print("Left flux:", balance["F_left"])
    print("Right flux:", balance["F_right"])
    print("Total source:", balance["Q_total"])
    print("Balance error:", balance["balance_error"])
    print("Relative error:", balance["relative_error"])


if __name__ == "__main__":
    main()