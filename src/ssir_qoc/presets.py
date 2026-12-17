"""Optimization presets, independent of physical propagation and target policy."""
from .optimization.config import OptimizationConfig


def nv_register_publication():
    """The v1.0.1 production numerical settings; seed and model supplied separately."""
    return OptimizationConfig(optimize_carrier=True)
