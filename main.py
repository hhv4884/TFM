import torch
import os
from core.experiment import run_experiment
from core.experiment import run_experiment
from graph_analysis.final_analysis.experiment_config import build_experiment_groups
from graph_analysis.final_analysis.generator import generate_all_comparative_panels


def experiment():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = "classification"
    n_classes = 2
    batch_size = 128
    epochs = 50
    input_neurons = 1000
    hidden_neurons = [800, 800, 800]
    n_samples = 10000
    n_informative = 100
    n_redundant = 250
    difficulties = [0.3, 0.6, 1.0]
    experiment_roots = []
    for experiment_number, difficulty in enumerate(difficulties, start=1):
        model_csv_path = run_experiment(
            task=task,
            n_samples=n_samples,
            n_classes=n_classes,
            n_informative=n_informative,
            n_redundant=n_redundant,
            cluster_std=None,
            class_sep=difficulty,
            batch_size=batch_size,
            input_neurons=input_neurons,
            hidden_layers=len(hidden_neurons),
            hidden_neurons=hidden_neurons,
            output_neurons=n_classes,
            device=device,
            thresholds=[90],
            epochs=epochs,
            experiment_name="final_experiment",
            model_id=f"difficulty_{difficulty}",
            backbone_alphas=None,
            calculate_disparity=True,
            disparity_alphas=[0.05],
            disparity_both_ends=True,
        )
        csv_root = os.path.join(model_csv_path, "csv")
        experiment_roots.append(csv_root)

    generate_final_panel(
        experiment_roots=experiment_roots,
        difficulties=difficulties,
        output_path="comparative_panels/final_panel.pdf",
    )


if __name__ == "__main__":
    experiment()
