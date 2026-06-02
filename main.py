import torch
from typing import Callable


class PSO:
    def __init__(self,
                 fitness: Callable[[float], float],
                 iters: int,
                 dim: int,
                 n_particles: int,
                 device: str) -> None:
        
        self.fitness_fn = fitness
        self.iters = iters
        self.dim = dim
        self.n_particles = n_particles
        self.device = device


    def run():
        pass


def fitness_fn(x: float) -> float:
    '''
    Write your own fitness function. Here rastrigin function is used
    '''
    pass

def main() -> None:

    iters = 200
    dim = 15
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gbest, gbest_cost = PSO(
        fitness = fitness_fn,
        iters = iters,
        dim = dim,
        n_particles = 10000,
        device = device
    )

    print("Best cost:", gbest)

if __name__=="__main__":
    main()