from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import RegularGridInterpolator

from hapinn.autodiff import partial_derivative, second_partial_derivative


class BaseProblem:
    name: str = "base"
    input_dim: int = 1
    axis_names: tuple[str, ...] = ("x",)

    def __init__(self, config: dict) -> None:
        self.config = config
        self.bounds = np.asarray(config["bounds"], dtype=float)

    def sample_residual_points(self, n: int, seed: int) -> np.ndarray:
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=self.input_dim, seed=seed)
        unit = sampler.random(n=n)
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        return qmc.scale(unit, lower, upper).astype(np.float32)

    def sample_boundary_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def sample_initial_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def sample_observation_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def solution_transform(self, coords: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        return raw

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def field_names(self) -> list[str]:
        return []

    def exact_field(self, name: str, coords: np.ndarray) -> np.ndarray:
        raise KeyError(name)

    def evaluation_grid(self, grid_size: int) -> tuple[np.ndarray, dict]:
        axes = [np.linspace(lo, hi, grid_size, dtype=np.float32) for lo, hi in self.bounds]
        if self.input_dim == 1:
            coords = axes[0][:, None]
            meta = {
                "shape": [grid_size],
                "axes": axes,
                "axis_names": list(self.axis_names),
            }
            return coords, meta

        mesh = np.meshgrid(*axes, indexing="ij")
        coords = np.stack([axis.reshape(-1) for axis in mesh], axis=1).astype(np.float32)
        meta = {
            "shape": [grid_size] * self.input_dim,
            "axes": axes,
            "axis_names": list(self.axis_names),
        }
        return coords, meta


class Poisson1DProblem(BaseProblem):
    name = "poisson_1d"
    input_dim = 1
    axis_names = ("x",)

    def sample_boundary_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        coords = np.array([[0.0], [np.pi]], dtype=np.float32)
        targets = np.array([[0.0], [np.pi]], dtype=np.float32)
        return coords, targets

    def forcing(self, x: torch.Tensor) -> torch.Tensor:
        return (
            torch.sin(x)
            + 2.0 * torch.sin(2.0 * x)
            + 3.0 * torch.sin(3.0 * x)
            + 4.0 * torch.sin(4.0 * x)
            + 9.0 * torch.sin(9.0 * x)
        )

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        u_xx = second_partial_derivative(u, coords, dim=0)
        x = coords[:, 0:1]
        return -u_xx - self.forcing(x)

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        x = coords[:, 0:1]
        return (
            x
            + np.sin(x)
            + np.sin(2.0 * x) / 2.0
            + np.sin(3.0 * x) / 3.0
            + np.sin(4.0 * x) / 4.0
            + np.sin(9.0 * x) / 9.0
        ).astype(np.float32)


class InversePoisson1DProblem(BaseProblem):
    name = "inverse_poisson_1d"
    input_dim = 1
    axis_names = ("x",)

    def solution_transform(self, coords: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        if not bool(self.config.get("hard_boundary_constraint", False)):
            return raw
        x = coords[:, 0:1]
        return raw * x * (torch.pi - x) + x

    def sample_boundary_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        coords = np.array([[0.0], [np.pi]], dtype=np.float32)
        targets = np.array([[0.0], [np.pi]], dtype=np.float32)
        return coords, targets

    def sample_observation_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        count = max(int(n), 2)
        include_boundary = bool(self.config.get("include_boundary_observations", True))
        if include_boundary:
            coords = np.linspace(0.0, np.pi, count, dtype=np.float32)[:, None]
        else:
            interior = np.linspace(0.0, np.pi, count + 2, dtype=np.float32)[1:-1]
            coords = interior[:, None]
        return coords, self.exact_solution(coords)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        f = system.field("source", coords)
        u_xx = second_partial_derivative(u, coords, dim=0)
        return -u_xx - f

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        x = coords[:, 0:1]
        return (
            x
            + np.sin(x)
            + np.sin(2.0 * x) / 2.0
            + np.sin(3.0 * x) / 3.0
            + np.sin(4.0 * x) / 4.0
        ).astype(np.float32)

    def field_names(self) -> list[str]:
        return ["source"]

    def exact_field(self, name: str, coords: np.ndarray) -> np.ndarray:
        if name != "source":
            return super().exact_field(name, coords)
        x = coords[:, 0:1]
        return (
            np.sin(x)
            + 2.0 * np.sin(2.0 * x)
            + 3.0 * np.sin(3.0 * x)
            + 4.0 * np.sin(4.0 * x)
        ).astype(np.float32)


class BurgersProblem(BaseProblem):
    name = "burgers"
    input_dim = 2
    axis_names = ("x", "t")

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.viscosity = float(config.get("nu", 0.01 / np.pi))

    def solution_transform(self, coords: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        t = coords[:, 1:2]
        return raw * (x - 1.0) * (x + 1.0) * t - torch.sin(torch.pi * x)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        u_x = partial_derivative(u, coords, dim=0)
        u_t = partial_derivative(u, coords, dim=1)
        u_xx = second_partial_derivative(u, coords, dim=0)
        return u_t + u * u_x - self.viscosity * u_xx

    @staticmethod
    @lru_cache(maxsize=2)
    def _reference(nx: int, nt: int, viscosity: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, RegularGridInterpolator]:
        x_full = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
        t_grid = np.linspace(0.0, 1.0, nt, dtype=np.float64)
        interior = x_full[1:-1]
        dx = float(x_full[1] - x_full[0])

        def rhs(_t: float, state: np.ndarray) -> np.ndarray:
            u = np.zeros_like(x_full)
            u[1:-1] = state
            u_x = (u[2:] - u[:-2]) / (2.0 * dx)
            u_xx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
            return -state * u_x + viscosity * u_xx

        y0 = -np.sin(np.pi * interior)
        sol = solve_ivp(
            rhs,
            (0.0, 1.0),
            y0,
            t_eval=t_grid,
            method="RK45",
            rtol=1e-6,
            atol=1e-8,
        )
        snapshots = np.zeros((nt, nx), dtype=np.float64)
        snapshots[:, 1:-1] = sol.y.T
        interpolator = RegularGridInterpolator((t_grid, x_full), snapshots, bounds_error=False, fill_value=None)
        return x_full, t_grid, snapshots, interpolator

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        _, _, _, interpolator = self._reference(257, 257, self.viscosity)
        query = np.column_stack([coords[:, 1], coords[:, 0]])
        values = interpolator(query)
        return values.reshape(-1, 1).astype(np.float32)


class Helmholtz2DProblem(BaseProblem):
    name = "helmholtz_2d"
    input_dim = 2
    axis_names = ("x", "y")

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.wave_number = float(config.get("wave_number", 1.0))
        self.a1 = float(config.get("a1", 2.0))
        self.a2 = float(config.get("a2", 3.0))

    def solution_transform(self, coords: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        return raw * (x - 1.0) * (x + 1.0) * (y - 1.0) * (y + 1.0)

    def forcing(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        coeff = self.wave_number**2 - (self.a1 * np.pi) ** 2 - (self.a2 * np.pi) ** 2
        return coeff * torch.sin(self.a1 * torch.pi * x) * torch.sin(self.a2 * torch.pi * y)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        u_xx = second_partial_derivative(u, coords, dim=0)
        u_yy = second_partial_derivative(u, coords, dim=1)
        return u_xx + u_yy + self.wave_number**2 * u - self.forcing(coords)

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        return (np.sin(self.a1 * np.pi * x) * np.sin(self.a2 * np.pi * y)).astype(np.float32)


class Poisson2DProblem(BaseProblem):
    name = "poisson_2d"
    input_dim = 2
    axis_names = ("x", "y")

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.a = int(config.get("a", 10))
        self.scale = float(2 ** (4 * self.a))

    def solution_transform(self, coords: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        return raw * (x - 1.0) * x * (y - 1.0) * y

    def _poly(self, value: torch.Tensor) -> torch.Tensor:
        return torch.pow(value, self.a) * torch.pow(1.0 - value, self.a)

    def _poly_second(self, value: torch.Tensor) -> torch.Tensor:
        denom = torch.clamp(torch.square(value * (1.0 - value)), min=1e-12)
        poly = self._poly(value)
        bracket = self.a * torch.square(1.0 - 2.0 * value) - 2.0 * torch.square(value) + 2.0 * value - 1.0
        return self.a * bracket * poly / denom

    def forcing(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        px = self._poly(x)
        py = self._poly(y)
        pxx = self._poly_second(x)
        pyy = self._poly_second(y)
        u_xx = self.scale * pxx * py
        u_yy = self.scale * px * pyy
        return -(u_xx + u_yy)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        u_xx = second_partial_derivative(u, coords, dim=0)
        u_yy = second_partial_derivative(u, coords, dim=1)
        return -(u_xx + u_yy) - self.forcing(coords)

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        return (self.scale * (x**self.a) * ((1.0 - x) ** self.a) * (y**self.a) * ((1.0 - y) ** self.a)).astype(np.float32)


class DiffusionReactionInverseProblem(BaseProblem):
    name = "inverse_diffusion_reaction_1d"
    input_dim = 1
    axis_names = ("x",)

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.diffusion = float(config.get("diffusion", 0.01))

    def sample_boundary_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        coords = np.array([[0.0], [1.0]], dtype=np.float32)
        targets = np.zeros((2, 1), dtype=np.float32)
        return coords, targets

    def sample_observation_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        count = max(int(n), 2)
        coords = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
        return coords, self.exact_solution(coords)

    def forcing(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        return torch.sin(2.0 * torch.pi * x)

    def exact_reaction_rate(self, coords: np.ndarray | torch.Tensor):
        if isinstance(coords, torch.Tensor):
            x = coords[:, 0:1]
            return 0.1 + torch.exp(-0.5 * torch.square((x - 0.5) / 0.15))
        x = coords[:, 0:1]
        return (0.1 + np.exp(-0.5 * np.square((x - 0.5) / 0.15))).astype(np.float32)

    @staticmethod
    @lru_cache(maxsize=4)
    def _reference(diffusion: float, grid_size: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)

        def reaction_rate(x_values: np.ndarray) -> np.ndarray:
            return 0.1 + np.exp(-0.5 * np.square((x_values - 0.5) / 0.15))

        def ode(x_values: np.ndarray, y: np.ndarray) -> np.ndarray:
            u = y[0]
            du = y[1]
            k = reaction_rate(x_values)
            ddu = (np.sin(2.0 * np.pi * x_values) + k * u) / diffusion
            return np.vstack([du, ddu])

        def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
            return np.array([ya[0], yb[0]])

        guess = np.zeros((2, x.size), dtype=np.float64)
        solution = solve_bvp(ode, bc, x, guess, tol=1e-8, max_nodes=10000)
        if not solution.success:
            raise RuntimeError(f"Diffusion-reaction reference solve failed: {solution.message}")
        return x.astype(np.float32), solution.sol(x)[0].astype(np.float32)

    def residual(self, system, coords: torch.Tensor) -> torch.Tensor:
        u = system.solution(coords)
        k = system.field("reaction_rate", coords)
        u_xx = second_partial_derivative(u, coords, dim=0)
        return self.diffusion * u_xx - k * u - self.forcing(coords)

    def exact_solution(self, coords: np.ndarray) -> np.ndarray:
        x_ref, u_ref = self._reference(self.diffusion, 2049)
        values = np.interp(coords[:, 0], x_ref, u_ref)
        return values.reshape(-1, 1).astype(np.float32)

    def field_names(self) -> list[str]:
        return ["reaction_rate"]

    def exact_field(self, name: str, coords: np.ndarray) -> np.ndarray:
        if name != "reaction_rate":
            return super().exact_field(name, coords)
        return self.exact_reaction_rate(coords)


def build_problem(problem_config: dict) -> BaseProblem:
    name = problem_config["name"]
    mapping = {
        Poisson1DProblem.name: Poisson1DProblem,
        Poisson2DProblem.name: Poisson2DProblem,
        InversePoisson1DProblem.name: InversePoisson1DProblem,
        DiffusionReactionInverseProblem.name: DiffusionReactionInverseProblem,
        BurgersProblem.name: BurgersProblem,
        Helmholtz2DProblem.name: Helmholtz2DProblem,
    }
    if name not in mapping:
        raise KeyError(f"Unsupported problem '{name}'.")
    return mapping[name](problem_config)
