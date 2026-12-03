import numpy as np

from minipde.mesh import create_uniform_mesh
from models.diffusion_stationary import StationaryDiffusionProblem
from examples.activity1_diffusion import compute_energy_balance
from minipde.operators import assemble_interior, assemble_system
from minipde.linear_solvers import solve_numpy, solve_gauss_seidel

def create_test_problem():
    return StationaryDiffusionProblem(
        L=1.0,
        conductivity=lambda x: 1.0 + x,
        source=lambda x: np.zeros_like(x, dtype=float),
        u_left=10.0,
        h_robin=2.0,
        u_infinity=10.0,
    )

def test_interior_assembly():

    problem = create_test_problem()

    x, interfaces, dx = create_uniform_mesh(1.0, 5)

    A, b = assemble_interior(
        problem, x, interfaces, dx
    )

    expected_A = np.array([
        [-1.125,  2.5,   -1.375,  0.0,    0.0],
        [ 0.0,   -1.375, 3.0,   -1.625,  0.0],
        [ 0.0,    0.0,  -1.625,  3.5,   -1.875]
    ])

    expected_b = np.zeros(3)

    assert np.allclose(A, expected_A)
    assert np.allclose(b, expected_b)

def test_boundary_conditions():

    problem = create_test_problem()

    x, interfaces, dx = create_uniform_mesh(1.0, 5)

    A, b = assemble_system(
        problem, x, interfaces, dx
    )

    # Condición de contorno Dirichlet
    expected_first_row = np.array([
        1.0, 0.0, 0.0, 0.0, 0.0
    ])

    assert np.allclose(A[0], expected_first_row)
    assert np.isclose(b[0], 10.0)

    # Condición de contorno Robin 
    expected_last_row = np.array([
        0.0, 0.0, 0.0, -1.875, 2.375
    ])

    assert np.allclose(A[-1], expected_last_row)
    assert np.isclose(b[-1], 5.0)

def test_constant_reference_solution():

    problem = create_test_problem()

    x, interfaces, dx = create_uniform_mesh(1.0, 5)

    A, b = assemble_system(
        problem, x, interfaces, dx
    )

    u_numerical = solve_numpy(A, b)

    u_expected = np.full(5, 10.0)

    assert np.allclose(
        u_numerical,
        u_expected,
        atol=1e-12
    )

def test_gauss_seidel_matches_numpy():

    problem = create_test_problem()

    x, interfaces, dx = create_uniform_mesh(1.0, 5)

    A, b = assemble_system(
        problem, x, interfaces, dx
    )

    u_numpy = solve_numpy(A, b)

    u_gs, iterations, residual = solve_gauss_seidel(
        A,
        b,
        tol=1e-10
    )

    assert np.allclose(
        u_numpy,
        u_gs,
        atol=1e-8
    )

    assert residual < 1e-10

    assert iterations > 0

def test_manufactured_solution():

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

    problem = StationaryDiffusionProblem(
        L=1.0,
        conductivity=conductivity,
        source=source,
        u_left=20.0,
        h_robin=2.0,
        u_infinity=40.0 - 5.0 * np.pi,
    )

    x, interfaces, dx = create_uniform_mesh(1.0, 21)

    A, b = assemble_system(
        problem, x, interfaces, dx
    )

    u_numerical = solve_numpy(A, b)
    u_exact = exact_solution(x)

    error = np.linalg.norm(
        u_numerical - u_exact,
        ord=np.inf
    )

    assert error < 0.02

def test_energy_balance():

    # Manufactured problem
    def conductivity(x):
        return 1.0 + x

    def source(x):
        return (
            -10.0
            - 5.0 * np.pi * np.cos(np.pi * x)
            + 5.0 * np.pi**2 * (1.0 + x) * np.sin(np.pi * x)
        )

    problem = StationaryDiffusionProblem(
        L=1.0,
        conductivity=conductivity,
        source=source,
        u_left=20.0,
        h_robin=2.0,
        u_infinity=40.0 - 5.0 * np.pi,
    )

    # Generate mesh
    x, interfaces, dx = create_uniform_mesh(
        problem.L, 21
    )

    # Assemble system
    A, b = assemble_system(
        problem,
        x,
        interfaces,
        dx
    )

    # Solve system
    u_numerical = solve_numpy(A, b)

    # Compute energy balance
    balance = compute_energy_balance(
        problem,
        x,
        interfaces,
        dx,
        u_numerical
    )

    # Check discrete conservation
    assert abs(balance["balance_error"]) < 1e-10

    # Check relative conservation error
    assert balance["relative_error"] < 1e-10