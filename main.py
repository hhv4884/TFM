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
    p_inf = 1 / 10
    p_red = 1 / 4
    alpha = 10
    """
    initial-experiments: 
    experiments = [
        {
            "architectures": [(2500, [1000], n_classes)],
            "difficulties": [1.0],
            "thresholds": [None],
            "n_models": 5,
            "backbone_alphas": [0.01],
            "calculate_disparity": True,
            "disparity_alphas": [0.05],
            "disparity_both_ends": True,
        },
        {
            "architectures": [(2500, [1000], n_classes)],
            "difficulties": [0.5, 5.0],
            "thresholds": [None],
            "n_models": 1,
            "backbone_alphas": [0.01],
            "calculate_disparity": True,
            "disparity_alphas": [0.05],
            "disparity_both_ends": True,
        },
        {
            "architectures": [(2500, [1000], n_classes)],
            "difficulties": [1.0],
            "thresholds": [None, 50, 75, 90, 95, 99],
            "n_models": 1,
            "backbone_alphas": [0.05, 0.1],
            "calculate_disparity": True,
            "disparity_alphas": [0.5, 0.1, 0.05],
            "disparity_both_ends": True,
        },
        {
            "architectures": [
                (1000, [1000], n_classes),
                (1000, [2500], n_classes),
                (2500, [2500], n_classes),
            ],
            "difficulties": [1.0],
            "thresholds": [None],
            "n_models": 1,
            "backbone_alphas": [0.01],
            "calculate_disparity": True,
            "disparity_alphas": [0.05],
            "disparity_both_ends": True,
        },
        # de prueba para más de una capa
        {
            "architectures": [
                (2500, [1000, 1000], n_classes),
            ],
            "difficulties": [1.0],
            "thresholds": [None],
            "n_models": 1,
            "backbone_alphas": [0.01],
            "calculate_disparity": True,
            "disparity_alphas": [0.05],
            "disparity_both_ends": True,
        },
    ]
    """
    # final experiments
    experiments = [
        {
            "panel_group": "difficulty",
            "difficulty": 0.3,
            "thresholds": [50, 90, 95],
            "backbone_alphas": [0.05, 0.01, 0.1],
            "disparity_alphas": [0.5, 0.1, 0.05],
        },
        {
            "panel_group": "difficulty",
            "difficulty": 0.6,
            "thresholds": [50, 90, 95],
            "backbone_alphas": [0.05, 0.01, 0.1],
            "disparity_alphas": [0.5, 0.1, 0.05],
        },
        {
            "panel_group": "difficulty",
            "difficulty": 1.0,
            "thresholds": [50, 90, 95],
            "backbone_alphas": [0.05, 0.01, 0.1],
            "disparity_alphas": [0.5, 0.1, 0.05],
        },
    ]

    experiment_roots = {
        "difficulty": [],
        "backbone": None,
        "disparity": None,
        "threshold": None,
    }

    for experiment_number, config in enumerate(experiments, start=1):
        input_neurons = 1000
        hidden_neurons = [800, 700, 600]
        n_samples = input_neurons * alpha
        n_informative = int(p_inf * input_neurons)
        n_redundant = int(p_red * input_neurons)
        difficulty = config["difficulty"]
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
            thresholds=config["thresholds"],
            epochs=epochs,
            experiment_name=f"experiment_{experiment_number}",
            model_id=f"arch_1_difficulty_{difficulty}_rep_1",
            backbone_alphas=config["backbone_alphas"],
            calculate_disparity=True,
            disparity_alphas=config["disparity_alphas"],
            disparity_both_ends=True,
        )
        csv_root = os.path.join(model_csv_path, "csv")
        experiment_roots["difficulty"].append(csv_root)
        if difficulty == 1.0:
            experiment_roots["backbone"] = csv_root
            experiment_roots["disparity"] = csv_root
            experiment_roots["threshold"] = csv_root
    groups = build_experiment_groups(experiment_roots)
    generate_all_comparative_panels(
        experiment_groups=groups,
        output_root="comparative_panels",
    )


if __name__ == "__main__":
    # me van a salir graficas de 3x3
    # me tiene que quedar 1 en la que yo voy a pintar las capas y al final
    # me voy a quedar con lo que entra a la capa oculta.
    # con la dificultad 0.5, 1.0, 5.0: medir los umbrales(degree, clus),
    # el backbone(degree, clus), el disparity filter(degree, clus)
    # y el weighted_graph(strength, clustering)
    # + entropía = 4 gŕáficas
    # dificultad 1.0: umbrales(degree, clus) => 3
    # dificultad 1.0: backbone(degree, clus) => 3
    # dificultad 1.0: disparity_filter(degree, clus) => 3
    experiment()
