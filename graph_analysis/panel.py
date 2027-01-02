import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .data_loader import load_metric

PARTITIONS = (1,)
NEURON_TYPE = "in"


def get_best_epoch(csv_path):
    path = os.path.join(csv_path, "epochs_info.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No se encuentra {path}")
    df = pd.read_csv(path).dropna(subset=["val_loss"])
    if df.empty:
        raise ValueError(f"No hay val_loss válidos en {path}")
    return int(df.loc[df["val_loss"].idxmin(), "epoch"])


def load_inverse_entropy(csv_path, partition, neuron_type, epochs):
    path = os.path.join(csv_path, "entropy_index.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df = df[(df["partition"] == partition) & (df["neuron_type"] == neuron_type)]
    if df.empty:
        return None
    pivot = df.pivot_table(
        index="neuron_index",
        columns="epoch",
        values="entropy",
        aggfunc="mean",
    )
    if 0 not in pivot.columns:
        return None
    baseline = pivot[0]
    valid = np.isfinite(baseline) & (baseline > 0)
    pivot = pivot.loc[valid]
    baseline = baseline.loc[valid]
    if pivot.empty:
        return None
    normalized = pivot.rdiv(baseline, axis=0)
    normalized = normalized.replace(
        [np.inf, -np.inf],
        np.nan,
    )
    selected = [epoch for epoch in epochs if epoch in normalized.columns]
    normalized = normalized[selected]
    if normalized.empty:
        return None
    return {
        "mean": normalized.mean(axis=0),
        "std": normalized.std(axis=0, ddof=0),
    }


def load_loss(csv_path, epochs):
    path = os.path.join(csv_path, "epochs_info.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    df = df[df["epoch"].isin(epochs)]
    if df.empty:
        return None
    return df.set_index("epoch")[["train_loss", "val_loss"]]


def load_one_metric(
    csv_path,
    metric,
    partition,
    epochs,
    folder=None,
):
    method_path = os.path.join(csv_path, folder) if folder is not None else None
    if metric == "entropy":
        return load_inverse_entropy(
            csv_path,
            partition,
            NEURON_TYPE,
            epochs,
        )
    return load_metric(
        csv_path=csv_path,
        method_path=method_path,
        metric=metric,
        partition=partition,
        neuron_type=NEURON_TYPE,
        epochs=epochs,
    )


def aggregate_metric(
    csv_paths,
    metric,
    partition,
    epochs,
    folder=None,
):
    curves = []
    for csv_path in csv_paths:
        try:
            result = load_one_metric(
                csv_path=csv_path,
                metric=metric,
                partition=partition,
                epochs=epochs,
                folder=folder,
            )
        except (FileNotFoundError, ValueError, KeyError) as error:
            print(f"Advertencia en {csv_path}: {error}")
            continue
        if result is None:
            continue
        series_key = "std" if metric == "degree" else "mean"
        series = result[series_key].copy()
        series = series.reindex(epochs)
        curves.append(series)
    if not curves:
        return None
    data = pd.concat(curves, axis=1)
    return {
        "mean": data.mean(axis=1),
        "std": data.std(axis=1, ddof=0).fillna(0),
    }


def aggregate_loss(csv_paths, epochs):
    train_curves = []
    val_curves = []
    for csv_path in csv_paths:
        result = load_loss(csv_path, epochs)
        if result is None:
            continue
        train_curves.append(result["train_loss"].reindex(epochs))
        val_curves.append(result["val_loss"].reindex(epochs))
    if not train_curves:
        return None
    train_data = pd.concat(train_curves, axis=1)
    val_data = pd.concat(val_curves, axis=1)
    return {
        "train_mean": train_data.mean(axis=1),
        "train_std": train_data.std(axis=1, ddof=0).fillna(0),
        "val_mean": val_data.mean(axis=1),
        "val_std": val_data.std(axis=1, ddof=0).fillna(0),
    }


def plot_aggregated_result(ax, result, label):
    if result is None:
        return
    mean = result["mean"]
    std = result["std"].reindex(mean.index).fillna(0)
    x = mean.index.to_numpy(dtype=int)
    y = mean.to_numpy(dtype=float)
    deviation = std.to_numpy(dtype=float)
    ax.plot(x, y, linewidth=1.6, label=label)
    ax.fill_between(
        x,
        y - 0.1 * deviation,
        y + 0.1 * deviation,
        alpha=0.12,
    )


def plot_loss(ax, csv_paths, epochs, best_epochs):
    result = aggregate_loss(csv_paths, epochs)
    if result is None:
        return
    x = result["train_mean"].index.to_numpy(dtype=int)
    for name, mean_key, std_key in [
        ("Train loss", "train_mean", "train_std"),
        ("Validation loss", "val_mean", "val_std"),
    ]:
        mean = result[mean_key]
        std = result[std_key].reindex(mean.index).fillna(0)
        y = mean.to_numpy(dtype=float)
        deviation = std.to_numpy(dtype=float)
        ax.plot(x, y, linewidth=1.6, label=name)
        ax.fill_between(
            x,
            y - 0.1 * deviation,
            y + 0.1 * deviation,
            alpha=0.12,
        )
    if best_epochs:
        ax.axvline(
            round(float(np.median(best_epochs))),
            color="black",
            linestyle=":",
            linewidth=1.2,
        )


def plot_metric_row(
    ax,
    csv_paths,
    epochs,
    metric,
    folder,
):
    for partition in PARTITIONS:
        result = aggregate_metric(
            csv_paths=csv_paths,
            metric=metric,
            partition=partition,
            epochs=epochs,
            folder=folder,
        )
        plot_aggregated_result(
            ax,
            result,
            label=f"Layer {partition}",
        )


def load_pruning_data(csv_paths):
    all_data = []
    for csv_path in csv_paths:
        path = os.path.join(csv_path, "pruning_results.csv")
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        required = {
            "method",
            "actual_pruning",
            "pruned_val_loss",
        }
        if not required.issubset(df.columns):
            print(f"CSV de pruning incompleto: {path}")
            continue
        all_data.append(
            df[
                [
                    "method",
                    "target_pruning",
                    "actual_pruning",
                    "pruned_val_loss",
                ]
            ]
        )
    if not all_data:
        return None
    return pd.concat(all_data, ignore_index=True)


def plot_pruning(ax, csv_paths):
    data = load_pruning_data(csv_paths)
    if data is None or data.empty:
        return
    methods = [
        ("smallest", "Smallest"),
        ("random", "Random"),
        ("disparity", "Disparity"),
    ]
    for method, label in methods:
        method_data = data[data["method"] == method].copy()
        if method_data.empty:
            continue
        grouped = method_data.groupby("target_pruning")["pruned_val_loss"].agg(
    ["mean", "std"]
)
        grouped = grouped.sort_index()
        grouped["std"] = grouped["std"].fillna(0)
        x = grouped.index.to_numpy(dtype=float)
        y = grouped["mean"].to_numpy(dtype=float)
        deviation = grouped["std"].to_numpy(dtype=float)
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3,
            linewidth=1.6,
            label=label,
        )
        ax.fill_between(
            x,
            y - deviation,
            y + deviation,
            alpha=0.12,
        )
    ax.set_xlabel("Removed edges (%)")
    ax.set_ylabel("Pruned validation loss")


def generate_teacher_panel(
    parameter_groups,
    panel_title,
    output_path,
):
    if not parameter_groups:
        raise ValueError("No se han proporcionado grupos de experimentos.")
    methods = [
        (
            "Threshold 90 - Degree",
            "degree",
            "threshold_90",
        ),
        (
            "Threshold 90 - Clustering",
            "clustering",
            "threshold_90",
        ),
        (
            "Disparity - Degree",
            "degree",
            "disparity_alpha_0.05_both_ends_True",
        ),
        (
            "Disparity - Clustering",
            "clustering",
            "disparity_alpha_0.05_both_ends_True",
        ),
        (
            "Strength",
            "strength",
            None,
        ),
        (
            "Weighted clustering",
            "weighted_clustering",
            None,
        ),
        (
            "Inverse entropy",
            "entropy",
            None,
        ),
    ]
    all_paths = [path for paths in parameter_groups.values() for path in paths]
    best_epochs_by_path = {}
    for path in all_paths:
        try:
            best_epochs_by_path[path] = get_best_epoch(path)
        except (FileNotFoundError, ValueError) as error:
            print(f"Advertencia: {error}")
    if not best_epochs_by_path:
        raise ValueError("No hay experimentos válidos para representar.")
    max_epoch = max(best_epochs_by_path.values()) + 10
    epochs = list(range(max_epoch + 1))
    n_columns = len(parameter_groups)
    fig, axes = plt.subplots(
        9,
        n_columns,
        figsize=(5 * n_columns, 27),
        squeeze=False,
    )
    for col, (parameter, csv_paths) in enumerate(parameter_groups.items()):
        valid_paths = [path for path in csv_paths if path in best_epochs_by_path]
        if not valid_paths:
            continue
        best_epochs = [best_epochs_by_path[path] for path in valid_paths]
        ax = axes[0, col]
        plot_loss(
            ax,
            valid_paths,
            epochs,
            best_epochs,
        )
        ax.set_title(str(parameter), fontsize=12)
        for row, (title, metric, folder) in enumerate(
            methods,
            start=1,
        ):
            ax = axes[row, col]
            plot_metric_row(
                ax=ax,
                csv_paths=valid_paths,
                epochs=epochs,
                metric=metric,
                folder=folder,
            )
        ax = axes[8, col]
        plot_pruning(ax, valid_paths)
        for row in range(9):
            ax = axes[row, col]
            ax.grid(alpha=0.25)
            if row != 8:
                ax.set_xlabel("Epoch")
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(
                    handles,
                    labels,
                    fontsize=7,
                    frameon=False,
                )
    for row in range(9):
        row_axes = [
            axes[row, col]
            for col in range(n_columns)
            if axes[row, col].lines or axes[row, col].collections
        ]
        if not row_axes:
            continue
        y_min = min(ax.get_ylim()[0] for ax in row_axes)
        y_max = max(ax.get_ylim()[1] for ax in row_axes)
        for ax in axes[row, :]:
            ax.set_ylim(y_min, y_max)
    row_labels = [
        "Train / Validation loss",
        r"Threshold 90 - Degree - $\sigma_t/\sigma_0$",
        r"Threshold 90 - Clustering - $c_t/c_0$",
        r"Disparity - Degree - $\sigma_t/\sigma_0$",
        r"Disparity - Clustering - $c_t/c_0$",
        r"Strength - $s_t/s_0$",
        r"Weighted clustering - $c_t/c_0$",
        r"Inverse entropy - $H_0/H_t$",
        "Pruning - Validation loss",
    ]
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=9)
    fig.suptitle(
        panel_title,
        fontsize=16,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(
        output_path,
        format="pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Panel guardado en: {output_path}")
