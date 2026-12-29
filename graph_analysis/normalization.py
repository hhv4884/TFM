import numpy as np


def normalize_neuron_metrics(data, epochs, value_column):
    if data.empty:
        return None
    pivot = data.pivot_table(
        index="neuron_index",
        columns="epoch",
        values=value_column,
        aggfunc="mean",
    )
    if 0 not in pivot.columns:
        raise ValueError(f"No se encuentra la época 0 en {value_column}.")
    baseline = pivot[0]
    valid = np.isfinite(baseline) & (baseline != 0)
    pivot = pivot.loc[valid]
    if pivot.empty:
        return None
    baseline = baseline.loc[valid]
    normalized = pivot.div(baseline, axis=0)
    selected = [epoch for epoch in epochs if epoch in normalized.columns]
    normalized = normalized[selected]
    return {
        "mean": normalized.mean(axis=0),
        "std": normalized.std(axis=0, ddof=0),
    }


def normalize_degree_metrics(data, epochs):
    if data.empty:
        return None
    data = data.copy()
    baseline_rows = data.loc[data["epoch"] == 0]
    if len(baseline_rows) != 1:
        if baseline_rows.empty:
            raise ValueError("No se encuentra la época 0 en degree.")
        raise ValueError(
            "Se esperaba un único valor baseline para degree en la época 0."
        )
    baseline_mean = float(baseline_rows["mean"].iloc[0])
    baseline_std = float(baseline_rows["std_dev"].iloc[0])
    if not np.isfinite(baseline_mean) or baseline_mean == 0:
        return None
    if not np.isfinite(baseline_std) or baseline_std == 0:
        return None
    data = data.set_index("epoch").sort_index()
    selected = [epoch for epoch in epochs if epoch in data.index]
    selected_data = data.loc[selected]
    return {
        "mean": selected_data["mean"] / baseline_mean,
        "std": selected_data["std_dev"] / baseline_std,
    }
