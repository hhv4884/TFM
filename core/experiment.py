import os
import torch.nn as nn
from .models import MLP
from .train import train_model, evaluate_model
from metrics.analysis import analyze_pruning_results
from .utils import create_dimensions_string


def run_experiment(
    train_loader,
    val_loader,
    input_neurons,
    hidden_layers,
    hidden_neurons,
    output_neurons,
    device,
    thresholds,
    epochs,
    experiment_name,
    model_id,
    backbone_alphas=(0.01,),
    calculate_disparity=False,
    disparity_alphas=(0.05,),
    disparity_both_ends=True,
    n_samples=None,
    calculate_pruning=True,
    pruning_percentages=range(0, 100, 5),
    task_type="regression",
):
    if backbone_alphas is not None:
        if isinstance(backbone_alphas, (int, float)):
            backbone_alphas = [backbone_alphas]
        else:
            backbone_alphas = list(backbone_alphas)
    if isinstance(disparity_alphas, (int, float)):
        disparity_alphas = [disparity_alphas]
    else:
        disparity_alphas = list(disparity_alphas)
    dimensions = create_dimensions_string(
        input_neurons,
        hidden_neurons,
        output_neurons,
    )
    relative_model_path = os.path.join(
        str(n_samples),
        f"teacher_{task_type}",
        dimensions,
        experiment_name,
        f"model_{model_id}",
    )
    csv_model_path = os.path.join(
        "trained_model_csv",
        relative_model_path,
    )
    pdf_model_path = os.path.join(
        "trained_models_pdf",
        relative_model_path,
    )
    os.makedirs(csv_model_path, exist_ok=True)
    os.makedirs(pdf_model_path, exist_ok=True)
    csv_path = os.path.join(csv_model_path, "csv")
    model = MLP(
        hidden_layers,
        input_neurons,
        hidden_neurons,
        output_neurons,
    ).to(device)
    train_model(
        model,
        train_loader,
        val_loader,
        csv_path,
        device,
        epochs,
        thresholds,
        backbone_alphas,
        calculate_disparity,
        disparity_alphas,
        disparity_both_ends,
        task_type,
    )
    if calculate_pruning:
        if task_type == "regression":
            criterion = nn.MSELoss()
        elif task_type == "classification":
            criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Tarea desconocida: {task_type}")
        analyze_pruning_results(
            model=model,
            val_loader=val_loader,
            device=device,
            evaluate_fn=evaluate_model,
            criterion=criterion,
            task_type=task_type,
            csv_path=csv_path,
            pruning_percentages=pruning_percentages,
            random_repetitions=3,
            both_ends=disparity_both_ends,
        )
    return csv_model_path
