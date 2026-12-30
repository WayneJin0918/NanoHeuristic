"""Nano Baseline (134 B): Vanilla Fixed-LR SGD on Real 76,330-Param Fashion-MNIST MLP."""


class Optimizer:
    def step(self, params, grads, t):
        return [-0.04 * g for g in grads]
