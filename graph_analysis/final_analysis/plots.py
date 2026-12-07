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
    partition,
    neuron_type,
    best_epochs,
    output_path,
    window=10,
):
    base_method = method
    for suffix in ("0.3", "0.6", "1.0"):
        ending = f"_{suffix}"
        if method.endswith(ending):
            base_method = method[:-len(ending)]
            break
    metrics = METRICS[base_method]
    fig, axes = plt.subplots(
        3,
        3,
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
            result = load_metric(
                csv_path=config["data_path"],
                method_path=config["method_path"],
                metric=metric,
                partition=partition,
                neuron_type=neuron_type,
                epochs=epochs,
            )
            if result is None:
                ax.set_title(f"{metric} - {config['label']}\nSin datos")
                ax.grid(alpha=0.25)
                continue
            mean = result["mean"]
            std = result["std"]
            x = mean.index.to_numpy(dtype=int)
            y = mean.to_numpy(dtype=float)
            deviation = std.to_numpy(dtype=float) * 0.1
            ax.plot(
                x,
                y,
                linewidth=2,
            )
            ax.fill_between(
                x,
                y - deviation,
                y + deviation,
                alpha=0.2,
            )
            ax.axvline(best_epoch, color="black", linestyle=":", linewidth=1.2)
            if row == 0:
                ax.set_title(f"{config['label']}\n")
            else:
                ax.set_title("")
            ax.set_xlabel("Epoch")
            if col == 0:
                ylabel = {
                    "degree": r"$g_0 / g_{\mathrm{epoch}}$",
                    "clustering": r"$C_0 / C_{\mathrm{epoch}}$",
                    "entropy": r"$H_0 / H_{\mathrm{epoch}}$",
                    "strength": r"$S_0 / S_{\mathrm{epoch}}$",
                    "weighted_clustering": r"$C_{w,0} / C_{w,\mathrm{epoch}}$",
                }
                ax.set_ylabel(ylabel.get(metric, metric))
            else:
                ax.set_ylabel("")
            ax.grid(alpha=0.25)
    fig.suptitle(
        f"Partition {partition} " f"| Neuron type: {neuron_type}",
        fontsize=15,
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
