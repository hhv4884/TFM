import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .data_loader import load_metric


def get_best_epoch(csv_path):
    path = os.path.join(csv_path, "epochs_info.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=["test_loss"])
    if df.empty:
        raise ValueError(f"No hay test_loss válidos en {path}")
    return int(df.loc[df["test_loss"].idxmin(), "epoch"])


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
        raise ValueError("No se encuentra la época 0 en entropy.")
    baseline = pivot[0]
    valid = np.isfinite(baseline) & (baseline > 0)
    pivot = pivot.loc[valid]
    baseline = baseline.loc[valid]
    if pivot.empty:
        return None
    # (1/H_epoch) / (1/H_0) = H_0 / H_epoch
    normalized = pivot.rdiv(baseline, axis=0)
    normalized = normalized.replace([np.inf, -np.inf], np.nan)
    selected = [epoch for epoch in epochs if epoch in normalized.columns]
    normalized = normalized[selected]
    return {
        "mean": normalized.mean(axis=0),
        "std": normalized.std(axis=0, ddof=0),
    }


def plot_metric(
    ax,
    csv_path,
    method_path,
    metric,
    partition,
    neuron_type,
    epochs,
    best_epoch,
    label,
):
    result = load_metric(
        csv_path=csv_path,
        method_path=method_path,
        metric=metric,
        partition=partition,
        neuron_type=neuron_type,
        epochs=epochs,
    )
    if result is None:
        return
    mean = result["mean"]
    std = result["std"]
    x = mean.index.to_numpy(dtype=int)
    y = mean.to_numpy(dtype=float)
    deviation = std.to_numpy(dtype=float) * 0.1
    ax.plot(x, y, linewidth=1.8, label=label)
    ax.fill_between(
        x,
        y - deviation,
        y + deviation,
        alpha=0.15,
    )


def generate_final_panel(
    experiment_roots,
    difficulties,
    output_path,
):
    partitions = (1, 2, 3)
    neuron_type = "in"
    methods = [
        ("threshold", "degree", "threshold_90"),
        ("threshold", "clustering", "threshold_90"),
        (
            "disparity",
            "degree",
            "disparity_alpha_0.05_both_ends_True",
        ),
        (
            "disparity",
            "clustering",
            "disparity_alpha_0.05_both_ends_True",
        ),
        ("weighted", "strength", None),
        ("weighted", "weighted_clustering", None),
        ("entropy", "entropy", None),
    ]
    fig, axes = plt.subplots(
        8,
        3,
        figsize=(19, 27),
        squeeze=False,
    )
    for col, (csv_path, difficulty) in enumerate(zip(experiment_roots, difficulties)):
        best_epoch = get_best_epoch(csv_path)
        epochs = list(range(best_epoch + 11))
        ax = axes[0, col]
        epochs_df = pd.read_csv(os.path.join(csv_path, "epochs_info.csv"))
        epochs_df = epochs_df[epochs_df["epoch"] <= best_epoch + 10]
        ax.plot(
            epochs_df["epoch"],
            epochs_df["train_loss"],
            linewidth=1.8,
            label="Train loss",
        )
        ax.plot(
            epochs_df["epoch"],
            epochs_df["test_loss"],
            linewidth=1.8,
            label="Validation loss",
        )
        ax.axvline(
            best_epoch,
            color="black",
            linestyle=":",
            linewidth=1.2,
        )
        for partition in partitions:
            for row, (method, metric, folder) in enumerate(methods, start=1):
                ax = axes[row, col]
                if method == "entropy":
                    result = load_inverse_entropy(
                        csv_path,
                        partition,
                        neuron_type,
                        epochs,
                    )
                    if result is not None:
                        mean = result["mean"]
                        std = result["std"]
                        x = mean.index.to_numpy(dtype=int)
                        y = mean.to_numpy(dtype=float)
                        deviation = std.to_numpy(dtype=float) * 0.1
                        ax.plot(
                            x,
                            y,
                            linewidth=1.8,
                            label=f"Layer {partition}",
                        )
                        ax.fill_between(
                            x,
                            y - deviation,
                            y + deviation,
                            alpha=0.15,
                        )
                else:
                    method_path = (
                        os.path.join(csv_path, folder) if folder is not None else None
                    )
                    plot_metric(
                        ax=ax,
                        csv_path=csv_path,
                        method_path=method_path,
                        metric=metric,
                        partition=partition,
                        neuron_type=neuron_type,
                        epochs=epochs,
                        best_epoch=best_epoch,
                        label=f"Layer {partition}",
                    )
                ax.axvline(
                    best_epoch,
                    color="black",
                    linestyle=":",
                    linewidth=1.2,
                )
        for row in range(8):
            ax = axes[row, col]
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(
                    f"Difficulty = {difficulty}",
                    fontsize=13,
                )
        for row in range(8):
            handles, labels = axes[row, col].get_legend_handles_labels()
            if handles:
                axes[row, col].legend(
                    handles,
                    labels,
                    fontsize=7,
                    frameon=False,
                )
    row_labels = [
    r"Train / Validation loss - $L$",
    r"Threshold 90 - Degree - $\frac{g_{\mathrm{epoch}}}{g_0}$",
    r"Threshold 90 - Clustering - $\frac{c_{\mathrm{epoch}}}{c_0}$",
    r"Disparity 0.05 - Degree - $\frac{g_{\mathrm{epoch}}}{g_0}$",
    r"Disparity 0.05 - Clustering - $\frac{c_{\mathrm{epoch}}}{c_0}$",
    r"Weighted graph - Strength - $\frac{s_{\mathrm{epoch}}}{s_0}$",
    r"Weighted graph - Bipartite clustering - $\frac{c_{\mathrm{epoch}}}{c_0}$",
    r"Inverse entropy - $\frac{H_0}{H_{\mathrm{epoch}}}$",
]
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=10)
    fig.tight_layout()
    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True,
    )
    fig.savefig(
        output_path,
        format="pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
