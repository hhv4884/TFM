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
        raise ValueError("No se encuentra la época 0.")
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
    data = data.set_index("epoch").sort_index()
    if 0 not in data.index:
        raise ValueError("No se encuentra la época 0 en degree.")
    baseline_values = data.loc[0, "mean"]
    if isinstance(baseline_values, (np.ndarray, list)):
        baseline_values = np.asarray(baseline_values)
    if hasattr(baseline_values, "ndim") and baseline_values.ndim > 0:
        if len(baseline_values) != 1:
            raise ValueError(
                f"Hay varios valores baseline para degree en epoch 0: "
                f"{baseline_values}"
            )
        baseline = float(baseline_values.iloc[0])
    else:
        baseline = float(baseline_values)
    if not np.isfinite(baseline) or baseline == 0:
        return None
    selected = [epoch for epoch in epochs if epoch in data.index]
    selected_data = data.loc[selected]
    return {
        "mean": selected_data["mean"] / baseline,
        "std": selected_data["std_dev"] / abs(baseline),
    }
