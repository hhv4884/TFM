import os
import matplotlib.pyplot as plt

from .data_loader import load_metric

METRICS = {
    "backbone_by_difficulty": [
        "degree",
        "clustering",
        "entropy",
    ],
    "disparity_by_difficulty": [
        "degree",
        "clustering",
        "entropy",
    ],
    "threshold_by_difficulty": [
        "degree",
        "clustering",
        "entropy",
    ],
    "weighted_graph_by_difficulty": [
        "strength",
        "weighted_clustering",
        "entropy",
    ],
    "backbone_by_alpha": [
        "degree",
        "clustering",
        "entropy",
    ],
    "disparity_by_alpha": [
        "degree",
        "clustering",
        "entropy",
    ],
    "threshold_by_percentile": [
        "degree",
        "clustering",
        "entropy",
    ],
}


def plot_comparative_panel(
    columns,
    method,
    partitions,
    neuron_type,
    best_epochs,
    output_path,
    window=10,
):
    base_method = method
    for suffix in ("0.3", "0.6", "1.0"):
        ending = f"_{suffix}"
        if method.endswith(ending):
            base_method = method[: -len(ending)]
            break
    metrics = METRICS[base_method]
    fig, axes = plt.subplots(
        len(metrics),
        len(metrics),
        figsize=(17, 11),
        squeeze=False,
    )
    for col, config in enumerate(columns):
        best_epoch = best_epochs[col]
        epochs = list(
            range(
                0,
                best_epoch + window + 1,
            )
        )
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            for partition in partitions:
                result = load_metric(
                    csv_path=config["data_path"],
                    method_path=config["method_path"],
                    metric=metric,
                    partition=partition,
                    neuron_type=neuron_type,
                    epochs=epochs,
                )
                if result is None:
                    continue
                mean = result["mean"]
                std = result["std"]
                x = mean.index.to_numpy(dtype=int)
                y = mean.to_numpy(dtype=float)
                deviation = std.to_numpy(dtype=float) * 0.1
                ax.plot(x, y, linewidth=2, label=f"Layer {partition}")
                ax.fill_between(
                    x,
                    y - deviation,
                    y + deviation,
                    alpha=0.15,
                )
                ax.axvline(best_epoch, color="black", linestyle=":", linewidth=1.2)
                ax.set_xlabel("Epoch")
                if col == 0:
                    ylabel = {
                        "degree": r"$\frac{g_{\mathrm{epoch}}}{g_0}$",
                        "clustering": r"$\frac{C_{\mathrm{epoch}}}{C_0}$",
                        "entropy": r"$\frac{H_{\mathrm{epoch}}}{H_0}$",
                        "strength": r"$\frac{S_{\mathrm{epoch}}}{S_0}$",
                        "weighted_clustering": r"$\frac{C_{w,\mathrm{epoch}}}{C_{w,0}}$",
                    }
                    ax.set_ylabel(ylabel.get(metric, metric))
                else:
                    ax.set_ylabel("")
                ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(partitions),
            frameon=False,
        )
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
