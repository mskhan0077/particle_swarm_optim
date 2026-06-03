import torch
from typing import Callable
import warnings
warnings.filterwarnings("ignore")



class PSO:
    def __init__(self,
                 fitness: Callable[[float], float],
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


    def run(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device=self.device).manual_seed(self.seed)
        low, high = self.bounds

        pos = torch.empty(self.n_particles, self.dim, device=self.device).uniform_(low, high, generator=g)
        vel = torch.empty(self.n_particles, self.dim, device=self.device).uniform_(-abs(high-low),
                                                                                   abs(high-low),
                                                                                   generator=g)
        
        cost = self.fitness_fn(pos)
        p_best = pos.clone()
        p_best_cost = cost.clone()

        g_idx = torch.argmin(p_best_cost)
        g_best = p_best[g_idx].clone()
        g_best_cost = p_best_cost[g_idx].clone()

        for i in range(self.iters):
            r1 = torch.rand(self.n_particles, self.dim, device=self.device, generator=g)
            r2 = torch.rand(self.n_particles, self.dim, device=self.device, generator=g)

            vel = (self.w * vel + self.c1 * r1 * (p_best - pos) + self.c2 * r2 * (g_best - pos))
            pos = pos + vel
            pos = pos.clamp_(low, high)

            cost = self.fitness_fn(pos)

            improved = cost < p_best_cost
            p_best[improved] = pos[improved]
            p_best_cost[improved] = cost[improved]

            g_idx = torch.argmin(p_best_cost)
            if p_best_cost[g_idx] < g_best_cost:
                g_best = p_best[g_idx].clone()
                g_best_cost = p_best_cost[g_idx].clone()
        
        return g_best, g_best_cost




def fitness_fn(x: torch.Tensor) -> torch.Tensor:
    '''
    Write your own fitness function. Here rastrigin function is used
    '''
    A = 10.0
    return A * x.shape[1] + (x**2 - A * torch.cos(2 * torch.pi * x)).sum(dim=1)


def main() -> None:

    #Parameters to tune
    iters = 5000
    dim = 20 # Change as per your fitness_fn
    n_particles = 30000
    inertia = 0.7
    cog_coefficient = 1.5
    soc_coefficient = 1.5
    bounds = (-1000, 1000)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    g_best, g_best_cost = PSO(
        fitness = fitness_fn,
        iters = iters,
        dim = dim,
        n_particles = n_particles,
        inertia = inertia,
        cog_coefficient = cog_coefficient,
        soc_coefficient = soc_coefficient,
        bounds = bounds,
        device = device
    ).run()

    print("Best pos:", g_best)
    print("Cost: ", g_best_cost)

if __name__=="__main__":
    main()