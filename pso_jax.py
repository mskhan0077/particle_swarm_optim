import jax
import jax.numpy as jnp
from jax import lax
from functools import partial
from typing import Callable
import warnings
warnings.filterwarnings("ignore")


class PSO:
    def __init__(self,
                 fitness: Callable[[jnp.ndarray], jnp.ndarray],
                 iters: int,
                 dim: int,
                 n_particles: int,
                 inertia: float,
                 cog_coefficient: float,
                 soc_coefficient: float,
                 bounds: tuple[float],
                 device: str) -> None:

        self.fitness_fn = fitness
        self.iters = iters
        self.dim = dim
        self.n_particles = n_particles
        self.w = inertia
        self.c1 = cog_coefficient
        self.c2 = soc_coefficient
        self.bounds = bounds

        self.device = device
        print("On device -> ", device)
        self.seed = 42

    @partial(jax.jit, static_argnames=("self",))
    def _run(self, key) -> tuple[jnp.ndarray, jnp.ndarray]:
        low, high = self.bounds

        key, kp, kv = jax.random.split(key, 3)
        pos = jax.random.uniform(kp, (self.n_particles, self.dim), minval=low, maxval=high)
        vel = jax.random.uniform(kv, (self.n_particles, self.dim),
                                 minval=-abs(high - low), maxval=abs(high - low))

        cost = self.fitness_fn(pos)
        p_best = pos
        p_best_cost = cost

        g_idx = jnp.argmin(p_best_cost)
        g_best = p_best[g_idx]
        g_best_cost = p_best_cost[g_idx]

        def step(carry, k):                       # k is this iteration's key, from xs
            pos, vel, p_best, p_best_cost, g_best, g_best_cost = carry
            k1, k2 = jax.random.split(k, 2)
            r1 = jax.random.uniform(k1, (self.n_particles, self.dim))
            r2 = jax.random.uniform(k2, (self.n_particles, self.dim))

            vel = self.w * vel + self.c1 * r1 * (p_best - pos) + self.c2 * r2 * (g_best - pos)
            pos = jnp.clip(pos + vel, low, high)

            cost = self.fitness_fn(pos)

            improved = cost < p_best_cost
            p_best = jnp.where(improved[:, None], pos, p_best)
            p_best_cost = jnp.where(improved, cost, p_best_cost)

            g_idx = jnp.argmin(p_best_cost)
            better = p_best_cost[g_idx] < g_best_cost
            g_best = jnp.where(better, p_best[g_idx], g_best)
            g_best_cost = jnp.where(better, p_best_cost[g_idx], g_best_cost)

            carry = (pos, vel, p_best, p_best_cost, g_best, g_best_cost)
            return carry, None

        keys = jax.random.split(key, self.iters)   # (iters, ...) — one key per step
        carry = (pos, vel, p_best, p_best_cost, g_best, g_best_cost)
        carry, _ = lax.scan(step, carry, keys)     # scan over keys as xs
        return carry[4], carry[5]

    def run(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        key = jax.random.key(self.seed)            # typed key; use PRNGKey on older JAX
        g_best, g_best_cost = self._run(key)
        g_best_cost.block_until_ready()
        return g_best, g_best_cost


def fitness_fn(x: jnp.ndarray) -> jnp.ndarray:
    '''
    Write your own fitness function. Here rastrigin function is used
    '''
    A = 10.0
    return A * x.shape[1] + (x**2 - A * jnp.cos(2 * jnp.pi * x)).sum(axis=1)


def main() -> None:

    # Parameters to tune
    iters = 5000
    dim = 20  # Change as per your fitness_fn
    n_particles = 30000
    inertia = 0.7
    cog_coefficient = 1.5
    soc_coefficient = 1.5
    bounds = (-1000, 1000)
    device = jax.default_backend()

    g_best, g_best_cost = PSO(
        fitness=fitness_fn,
        iters=iters,
        dim=dim,
        n_particles=n_particles,
        inertia=inertia,
        cog_coefficient=cog_coefficient,
        soc_coefficient=soc_coefficient,
        bounds=bounds,
        device=device
    ).run()

    print("Best pos:", g_best)
    print("Cost: ", g_best_cost)


if __name__ == "__main__":
    main()