
import os
import pandas as pd
from .plots import plot_comparative_panel


def get_best_epoch(csv_path):
    path = os.path.join(csv_path, "epochs_info.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=["test_loss"])
    if df.empty:
        raise ValueError(
            f"No hay test_loss válidos en {path}"
        )
    return int(
        df.loc[df["test_loss"].idxmin(), "epoch"]
    )


def get_partitions(csv_path):
    path = os.path.join(
        csv_path,
        "strength_index.csv",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No se encuentran particiones en {path}"
        )
    df = pd.read_csv(path)
    return sorted(
        df["partition"].unique().astype(int)
    )


def generate_panels(
    columns,
    method,
    output_root,
):
    best_epochs = [
        get_best_epoch(column["data_path"])
        for column in columns
    ]
    partitions = get_partitions(
        columns[0]["data_path"]
    )
    for partition in partitions:
        for neuron_type in ("in", "out"):
            output_dir = os.path.join(
                output_root,
                method,
                f"partition_{partition}",
                neuron_type,
            )
            output_path = os.path.join(
                output_dir,
                f"{method}_panel.pdf",
            )
            plot_comparative_panel(
                columns=columns,
                method=method,
                partition=partition,
                neuron_type=neuron_type,
                best_epochs=best_epochs,
                output_path=output_path,
            )


def generate_all_comparative_panels(
    experiment_groups,
    output_root,
):
    for method, columns in experiment_groups.items():
        if len(columns) != 3:
            raise ValueError(
                f"{method} necesita exactamente 3 columnas."
            )
        generate_panels(
            columns=columns,
            method=method,
            output_root=output_root,
        )
