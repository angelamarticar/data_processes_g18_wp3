"""Optional local scalability simulation (order-of-magnitude estimates only): training time vs data volume and scoring latency under concurrent load.

Requires the `bench` dependency group: `uv sync --group bench`.
"""

from olist_wp3.scalability.training import (
    bench_feature_build,
    bench_model_training,
    fit_scaling_exponent,
    machine_metadata,
)

__all__ = ["bench_feature_build", "bench_model_training", "fit_scaling_exponent", "machine_metadata"]
