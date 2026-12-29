import torch
import numpy as np
from .models import MLP


def initialize_clustering(weight, lam, n_blocks=10):
    n_rows, n_cols = weight.shape
    row_blocks = np.minimum(np.arange(n_rows) * n_blocks // n_rows, n_blocks - 1)
    col_blocks = np.minimum(np.arange(n_cols) * n_blocks // n_cols, n_blocks - 1)
    same_block = (row_blocks[:, None] == col_blocks[None, :]).astype(float)
    uniform_noise = np.random.uniform(0.0, 1.0, size=(n_rows, n_cols))
    scores = lam * same_block + uniform_noise
    original = weight.detach().cpu().numpy().copy()
    magnitudes = np.sort(np.abs(original).ravel())
    positions = np.argsort(scores.ravel())
    new_weights = np.zeros_like(original).ravel()
    new_weights[positions] = magnitudes
    new_weights = new_weights.reshape(n_rows, n_cols)
    new_weights *= np.sign(original)
    with torch.no_grad():
        weight.copy_(
            torch.tensor(new_weights, dtype=weight.dtype, device=weight.device)
        )


def initialize_popularity(weight, kappa):
    n_rows, n_cols = weight.shape
    a_r = np.random.normal(0.0, 1.0, size=n_rows)
    a_c = np.random.normal(0.0, 1.0, size=n_cols)
    uniform_noise = np.random.uniform(0.0, 1.0, size=(n_rows, n_cols))
    scores = kappa * (a_r[:, None] + a_c[None, :]) + uniform_noise
    original = weight.detach().cpu().numpy().copy()
    magnitudes = np.sort(np.abs(original).ravel())
    positions = np.argsort(scores.ravel())
    new_weights = np.zeros_like(original).ravel()
    new_weights[positions] = magnitudes
    new_weights = new_weights.reshape(n_rows, n_cols)
    new_weights *= np.sign(original)
    with torch.no_grad():
        weight.copy_(
            torch.tensor(new_weights, dtype=weight.dtype, device=weight.device)
        )


def create_teacher(
    teacher_type,
    input_neurons=100,
    hidden_neurons=None,
    output_neurons=10,
    lam=None,
    kappa=None,
    device="cpu",
):
    if hidden_neurons is None:
        raise ValueError("Se necesita hidden_neurons")
    teacher = MLP(
        layer_number=len(hidden_neurons),
        input_neurons=input_neurons,
        hidden_neurons=hidden_neurons,
        output_neurons=output_neurons,
    ).to(device)
    for layer in teacher.net:
        if isinstance(layer, torch.nn.Linear):
            if teacher_type == "clustering":
                initialize_clustering(
                    layer.weight,
                    lam=lam,
                    n_blocks=10,
                )
            elif teacher_type == "popularity":
                initialize_popularity(
                    layer.weight,
                    kappa=kappa,
                )
    return teacher


def generate_all_teachers(
    device="cpu",
    input_neurons=100,
    output_neurons=10,
):
    teachers = {}
    configurations = {
        "clustering": [0, 0.25, 0.5, 0.75, 1],
        "popularity": [0, 0.5, 1, 1.5, 2],
        "width": [100, 200, 400, 800],
        "depth": [1, 2, 3, 4],
    }
    for lam in configurations["clustering"]:
        key = f"clustering_lambda_{lam}"
        teachers[key] = [
            create_teacher(
                teacher_type="clustering",
                input_neurons=input_neurons,
                hidden_neurons=[100],
                output_neurons=output_neurons,
                lam=lam,
                device=device,
            )
            for _ in range(3)
        ]
    for kappa in configurations["popularity"]:
        key = f"popularity_kappa_{kappa}"
        teachers[key] = [
            create_teacher(
                teacher_type="popularity",
                input_neurons=input_neurons,
                hidden_neurons=[100],
                output_neurons=output_neurons,
                kappa=kappa,
                device=device,
            )
            for _ in range(3)
        ]
    for width in configurations["width"]:
        key = f"width_{width}"
        teachers[key] = [
            create_teacher(
                teacher_type="width",
                input_neurons=input_neurons,
                hidden_neurons=[width],
                output_neurons=output_neurons,
                device=device,
            )
            for _ in range(3)
        ]
    for depth in configurations["depth"]:
        key = f"depth_{depth}"
        teachers[key] = [
            create_teacher(
                teacher_type="depth",
                input_neurons=input_neurons,
                hidden_neurons=[100] * depth,
                output_neurons=output_neurons,
                device=device,
            )
            for _ in range(3)
        ]
    return teachers


def get_teacher_configurations():
    configurations = []
    for lam in [0, 0.25, 0.5, 0.75, 1]:
        configurations.append(
            {
                "name": f"clustering_lambda_{lam}",
                "teacher_type": "clustering",
                "parameter": lam,
                "hidden_neurons": [100],
            }
        )
    for kappa in [0, 0.5, 1, 1.5, 2]:
        configurations.append(
            {
                "name": f"popularity_kappa_{kappa}",
                "teacher_type": "popularity",
                "parameter": kappa,
                "hidden_neurons": [100],
            }
        )
    for width in [100, 200, 400, 800]:
        configurations.append(
            {
                "name": f"width_{width}",
                "teacher_type": "width",
                "parameter": width,
                "hidden_neurons": [width],
            }
        )
    for depth in [1, 2, 3, 4]:
        configurations.append(
            {
                "name": f"depth_{depth}",
                "teacher_type": "depth",
                "parameter": depth,
                "hidden_neurons": [100] * depth,
            }
        )
    return configurations
