import os
import pandas as pd
from .normalization import (
    normalize_neuron_metrics,
    normalize_degree_metrics,
)


def load_metric(
    csv_path,
    metric,
    partition,
    neuron_type,
    epochs,
    method_path=None,
):
    if metric == "degree":
        if method_path is None:
            raise ValueError("degree necesita method_path")
        path = os.path.join(
            method_path,
            "degree_index_metrics.csv",
        )
        if not os.path.isfile(path):
            return None
        df = pd.read_csv(path)
        df = df[(df["partition"] == partition) & (df["neuron_type"] == neuron_type)]
        if df.empty:
            return None
        return normalize_degree_metrics(df, epochs)
    metric_files = {
    "clustering": (
        method_path,
        "clustering_index.csv",
        "clustering_coefficient",
    ),
    "entropy": (
        csv_path,
        "entropy_index.csv",
        "entropy",
    ),
    "strength": (
        csv_path,
        "strength_index.csv",
        "strength",
    ),
    "weighted_clustering": (
        csv_path,
        "weighted_clustering_index.csv",
        "clustering_coefficient",
    ),
}
    if metric not in metric_files:
        raise ValueError(f"Métrica desconocida: {metric}")
    base_path, filename, value_column = metric_files[metric]
    if base_path is None:
        raise ValueError(f"{metric} necesita una ruta válida")
    path = os.path.join(base_path, filename)
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df = df[(df["partition"] == partition) & (df["neuron_type"] == neuron_type)]
    return normalize_neuron_metrics(
        df,
        epochs,
        value_column,
    )
