"""Critical-drift counterexample to using consecutive iterates as error bounds.

Model: one Brownian phase, variance 1, positive drift 1, rate-1 compound
Poisson negative exponential jumps of mean 1; q=0. Asymptotic drift is 0.
Exact desired first-passage generator is x*=0. The nonzero root expression
below uses a cancellation-free formula.
"""
import json
import math
import time
from pathlib import Path


def residual(x):
    # Algebraically identical to .5*x*x-x-1+1/(1-x), without cancellation.
    return x*x * (0.5 + 1/(1-x))


def derivative(x):
    return 2*x*(0.5+1/(1-x)) + x*x/(1-x)**2


def fixed_point(x):
    missing_mass = -x/(1-x)
    return -2*missing_mass/(1+math.sqrt(1+2*missing_mass))


def run():
    start = time.perf_counter()
    x = -2/(1+math.sqrt(3))
    samples = []
    targets = {10, 100, 1000, 10000, 100000}
    for k in range(1, 2000001):
        new = fixed_point(x)
        delta = abs(new-x)
        x = new
        if k in targets:
            samples.append(dict(iteration=k, forward_error=abs(x),
                                delta=delta, residual=residual(x),
                                k_times_error=k*abs(x)))
        if delta <= 1e-12:
            break
    result = dict(
        model={'sigma_squared':1.,'drift':1.,'jump_rate':1.,
               'exponential_rate':1.,'killing_q':0.,'kappa':0.,
               'exact_solution':0.},
        paper_stopping_rule=dict(iterations=k, solution=x,
                                 forward_error=abs(x), delta=delta,
                                 residual=residual(x),
                                 seconds=time.perf_counter()-start),
        asymptotic_error_constant=2/3,
        samples=samples,
    )
    x = -2/(1+math.sqrt(3))
    newton = []
    for k in range(50):
        new = x-residual(x)/derivative(x)
        newton.append(dict(iteration=k+1, error=abs(new),
                           error_ratio=abs(new/x), residual=residual(new)))
        x = new
    result['unconstrained_newton_last_five'] = newton[-5:]
    result['conservation_reduced_solution'] = 0.
    out = Path(__file__).with_name('critical_scalar_results.json')
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
