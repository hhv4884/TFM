import os
import math
import csv
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from .csv_utils import (
    update_csv_clustering_info,
    update_csv_degree_info,
    update_csv_strength_info,
    update_csv_weighted_clustering_info,
    update_csv_disparity_info,
    update_csv_entropy_info,
)


def degree_distribution(degrees):
    degrees = degrees.detach().cpu().long()
    unique_degrees, counts = torch.unique(degrees, return_counts=True)
    probabilities = counts.float() / len(degrees) * 100
    return unique_degrees, counts, probabilities


def degree_index(weight, epoch, threshold, degree_path, partition_number):
    mask = torch.abs(weight) > threshold
    in_degree = mask.sum(dim=1)
    out_degree = mask.sum(dim=0)
    in_degree_values, in_degree_count, in_degree_probabilities = degree_distribution(
        in_degree
    )
    out_degree_values, out_degree_count, out_degree_probabilities = degree_distribution(
        out_degree
    )
    in_mean = in_degree.float().mean().item()
    in_median = in_degree.float().median().item()
    in_std_dev = in_degree.float().std(unbiased=False).item()
    out_mean = out_degree.float().mean().item()
    out_median = out_degree.float().median().item()
    out_std_dev = out_degree.float().std(unbiased=False).item()
    update_csv_degree_info(
        epoch,
        partition_number,
        in_degree_values,
        in_degree_count,
        in_degree_probabilities,
        out_degree_values,
        out_degree_count,
        out_degree_probabilities,
        in_mean,
        in_median,
        in_std_dev,
        out_mean,
        out_median,
        out_std_dev,
        degree_path,
    )


# coeficiente de clustering para cada neurona de la primera dimensión de A
def bip_clustering(A):
    A = A.float()
    H = A.shape[0]
    inter = A @ A.T
    deg = A.sum(dim=1)
    union = deg[:, None] + deg[None, :] - inter
    jac = inter / union.clamp(min=1)
    mask = (inter > 0) & ~torch.eye(H, dtype=torch.bool, device=A.device)
    cc = (jac * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return cc.cpu().numpy()


def clustering_index(weight, epoch, threshold, clustering_path, partition_number):
    mask = torch.abs(weight) > threshold
    A = mask.float()
    cc_in = bip_clustering(A)
    mean = float(np.mean(cc_in))
    median = float(np.median(cc_in))
    std_dev = float(np.std(cc_in))
    update_csv_clustering_info(
        epoch, partition_number, "in", cc_in, mean, median, std_dev, clustering_path
    )
    cc_out = bip_clustering(A.T)
    mean = float(np.mean(cc_out))
    median = float(np.median(cc_out))
    std_dev = float(np.std(cc_out))
    update_csv_clustering_info(
        epoch, partition_number, "out", cc_out, mean, median, std_dev, clustering_path
    )


def strength(weight):
    abs_weight = torch.abs(weight)
    input_strength = abs_weight.sum(dim=1)
    output_strength = abs_weight.sum(dim=0)
    return input_strength, output_strength


def strength_index(weight, epoch, strength_path, partition_number):
    input_strength, output_strength = strength(weight)
    update_csv_strength_info(
        epoch,
        partition_number,
        input_strength,
        output_strength,
        strength_path,
    )


def weighted_clustering(Kb):
    Kb = Kb.detach().double()
    wmax = Kb.abs().max()
    Ka = Kb.abs()
    Wsq = Ka**2
    P = Kb @ Kb.T
    Q = Wsq @ Wsq.T
    s = Ka.sum(dim=1)
    pair_w = s**2 - Wsq.sum(dim=1)
    num = (P**2).sum(dim=1) - torch.diagonal(P) ** 2 - Q.sum(dim=1) + torch.diagonal(Q)
    n_i = Kb.shape[0] - 1
    c = num / (n_i * wmax**2 * pair_w)
    c[~torch.isfinite(c)] = float("nan")
    return c


def input_weighted_bipartite_clustering(fc):
    W = fc.weight.detach().double()
    cc_in = weighted_clustering(W)
    cc_out = weighted_clustering(W.T)
    return cc_in, cc_out


def weighted_clustering_index(fc, epoch, clustering_path, partition_number):
    cc_in, cc_out = input_weighted_bipartite_clustering(fc)
    W = fc.weight.detach()
    n_edges = torch.count_nonzero(W).item()
    n_nodes_by_type = {"in": W.shape[0], "out": W.shape[1]}
    for neuron_type, coefficients in [
        ("in", cc_in),
        ("out", cc_out),
    ]:
        coefficients = coefficients.cpu().numpy()
        valid = coefficients[np.isfinite(coefficients)]
        if len(valid) > 0:
            mean = float(np.mean(valid))
            median = float(np.median(valid))
            std_dev = float(np.std(valid))
        else:
            mean = median = std_dev = float("nan")
        update_csv_weighted_clustering_info(
            epoch,
            partition_number,
            neuron_type,
            coefficients,
            mean,
            median,
            std_dev,
            clustering_path,
            n_edges,
            n_nodes_by_type[neuron_type],
        )


def backbone_index(
    weight,
    epoch,
    alpha,
    backbone_path,
    partition_number,
):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha debe estar entre 0 y 1.")
    abs_weight = torch.abs(weight.detach())
    n_edges = abs_weight.numel()
    n_selected = math.ceil(alpha * n_edges)
    backbone_mask = torch.zeros_like(
        abs_weight,
        dtype=torch.bool,
    )
    if n_selected > 0:
        selected_indices = torch.topk(
            abs_weight.reshape(-1),
            k=n_selected,
            largest=True,
            sorted=False,
        ).indices
        backbone_mask.view(-1)[selected_indices] = True
    backbone_weight = backbone_mask.float()
    degree_index(
        backbone_weight,
        epoch,
        0.5,
        backbone_path,
        partition_number,
    )
    clustering_index(
        backbone_weight,
        epoch,
        0.5,
        backbone_path,
        partition_number,
    )


def hidden_disparity_filter(fc1, alpha=0.05, both_ends=True):
    W1 = fc1.weight.detach()
    Ka = W1.abs().double()

    def p_value(dim):
        k = Ka.shape[dim]
        s = Ka.sum(dim=dim, keepdim=True)
        p = torch.where(s > 0, Ka / s.clamp(min=1e-15), 0.0)
        return (1 - p).clamp(min=0).pow(k - 1)

    keep = p_value(1) < alpha
    if both_ends:
        keep |= p_value(0) < alpha
    keep &= Ka > 0
    return keep


def disparity_filter_index(
    fc1, epoch, alpha, both_ends, disparity_path, partition_number=1
):
    keep = hidden_disparity_filter(fc1, alpha=alpha, both_ends=both_ends)
    update_csv_disparity_info(epoch, partition_number, keep, disparity_path)
    disparity_weight = keep.float()
    degree_index(disparity_weight, epoch, 0.5, disparity_path, partition_number)
    clustering_index(disparity_weight, epoch, 0.5, disparity_path, partition_number)


# para la matriz de pesos completa
def weight_entropy_matrix(W):
    a = W.detach().abs().double().flatten()
    tot = a.sum()
    if a.numel() == 0 or tot <= 0:
        return float("nan"), float("nan")
    p = a[a > 0] / tot
    H = float(-(p * torch.log(p)).sum())
    return H, H / float(np.log(a.numel()))


# para la entropía de cada neurona
def weight_entropy(W, axis=1):
    W = W.detach().abs().double()
    if W.numel() == 0:
        return np.array([])
    if axis == 0:
        W = W.T
    totals = W.sum(dim=1, keepdim=True)
    p = torch.where(totals > 0, W / totals.clamp(min=1e-12), torch.zeros_like(W))
    log_p = torch.zeros_like(p)
    mask = p > 0
    log_p[mask] = torch.log(p[mask])
    H = -(p * log_p).sum(dim=1)
    n_weights = W.shape[1]
    if n_weights > 1:
        H_norm = H / np.log(n_weights)
    else:
        H_norm = torch.zeros_like(H)
    return H_norm.cpu().numpy()


def entropy_index(weight, epoch, entropy_path, partition_number):
    entropy_in = weight_entropy(weight, axis=1)
    entropy_out = weight_entropy(weight, axis=0)
    update_csv_entropy_info(
        epoch,
        partition_number,
        entropy_in,
        entropy_out,
        entropy_path,
    )


def disparity_edge_scores(fc1, both_ends=True):
    W = fc1.weight.detach().abs().double()

    def p_values(dim):
        k = W.shape[dim]
        strength = W.sum(dim=dim, keepdim=True)
        p = torch.where(
            strength > 0,
            W / strength.clamp(min=1e-15),
            torch.zeros_like(W),
        )
        return (1 - p).clamp(min=0).pow(k - 1)

    p_row = p_values(1)
    if both_ends:
        p_col = p_values(0)
        scores = torch.minimum(p_row, p_col)
    else:
        scores = p_row
    return scores


def calculate_disparity_scores(model, both_ends=True):
    layers = get_linear_layers(model)
    return [
        disparity_edge_scores(layer, both_ends=both_ends).reshape(-1)
        for layer in layers
    ]


def disparity_pruning_masks(layers, disparity_scores, target_pruning):
    if not 0 <= target_pruning <= 100:
        raise ValueError("target_pruning debe estar entre 0 y 100.")
    if len(layers) != len(disparity_scores):
        raise ValueError("Los scores no coinciden con las capas lineales.")
    total_weights = sum(layer.weight.numel() for layer in layers)
    n_remove = round(total_weights * target_pruning / 100)
    all_scores = torch.cat(disparity_scores)
    sorted_indices = torch.argsort(all_scores, descending=True)
    keep_flat = torch.ones(
        total_weights,
        dtype=torch.bool,
        device=all_scores.device,
    )
    if n_remove > 0:
        keep_flat[sorted_indices[:n_remove]] = False
    masks = []
    offset = 0
    for layer in layers:
        n_weights = layer.weight.numel()
        mask = keep_flat[offset : offset + n_weights].reshape_as(layer.weight)
        masks.append(mask.to(layer.weight.device))
        offset += n_weights
    remaining_weights = sum(mask.sum().item() for mask in masks)
    actual_pruning = 100 * (1 - remaining_weights / total_weights)
    return masks, actual_pruning


def pruning(
    model,
    pruning_type,
    target_pruning,
    both_ends=True,
    disparity_scores=None,
):
    if not 0 <= target_pruning <= 100:
        raise ValueError("target_pruning debe estar entre 0 y 100.")
    layers = get_linear_layers(model)
    total_weights = sum(layer.weight.numel() for layer in layers)
    n_remove = round(total_weights * target_pruning / 100)
    if pruning_type == "random":
        permutation = torch.randperm(total_weights)
        keep_flat = torch.ones(total_weights, dtype=torch.bool)
        keep_flat[permutation[:n_remove]] = False
        masks = []
        offset = 0
        for layer in layers:
            n_weights = layer.weight.numel()
            mask = keep_flat[offset : offset + n_weights].reshape_as(layer.weight)
            masks.append(mask.to(layer.weight.device))
            offset += n_weights
    elif pruning_type == "magnitude":
        all_weights = torch.cat(
            [layer.weight.detach().abs().reshape(-1) for layer in layers]
        )
        keep_flat = torch.ones(
            total_weights,
            dtype=torch.bool,
            device=all_weights.device,
        )
        if n_remove > 0:
            smallest_indices = torch.argsort(all_weights)[:n_remove]
            keep_flat[smallest_indices] = False
        masks = []
        offset = 0
        for layer in layers:
            n_weights = layer.weight.numel()
            mask = keep_flat[offset : offset + n_weights].reshape_as(layer.weight)
            masks.append(mask)
            offset += n_weights
    elif pruning_type == "disparity":
        if disparity_scores is None:
            raise ValueError("Se deben proporcionar disparity_scores precalculados.")
        masks, actual_pruning = disparity_pruning_masks(
            layers=layers,
            disparity_scores=disparity_scores,
            target_pruning=target_pruning,
        )
        return masks, None, actual_pruning
    else:
        raise ValueError(f"Tipo de pruning desconocido: {pruning_type}")
    remaining_weights = sum(mask.sum().item() for mask in masks)
    actual_pruning = 100 * (1 - remaining_weights / total_weights)
    return masks, None, actual_pruning


def pruning_index(
    model,
    masks,
    val_loader,
    device,
    evaluate_fn,
    criterion,
    task_type,
    csv_path,
    pruning_type,
    target_pruning,
    actual_pruning,
    original_val_loss=None,
):
    layers = get_linear_layers(model)
    if len(layers) != len(masks):
        raise ValueError("El número de máscaras no coincide con las capas lineales.")
    for layer, mask in zip(layers, masks):
        if layer.weight.shape != mask.shape:
            raise ValueError(
                "La forma de una máscara no coincide con su matriz de pesos."
            )
    if original_val_loss is None:
        original_val_loss, _ = evaluate_fn(
            model, val_loader, criterion, device, task_type
        )
    original_weights = [layer.weight.detach().clone() for layer in layers]
    n_removed = sum(mask.numel() - mask.sum().item() for mask in masks)
    try:
        with torch.no_grad():
            for layer, mask in zip(layers, masks):
                layer.weight.mul_(
                    mask.to(
                        device=layer.weight.device,
                        dtype=layer.weight.dtype,
                    )
                )
        pruned_val_loss, _ = evaluate_fn(
            model, val_loader, criterion, device, task_type
        )
    finally:
        with torch.no_grad():
            for layer, original_weight in zip(layers, original_weights):
                layer.weight.copy_(original_weight)
    loss_increase = pruned_val_loss - original_val_loss
    os.makedirs(csv_path, exist_ok=True)
    pruning_csv = os.path.join(csv_path, "pruning_results.csv")
    columns = [
        "method",
        "target_pruning",
        "actual_pruning",
        "n_removed",
        "original_val_loss",
        "pruned_val_loss",
        "loss_increase",
    ]
    row = {
        "method": pruning_type,
        "target_pruning": target_pruning,
        "actual_pruning": actual_pruning,
        "n_removed": n_removed,
        "original_val_loss": original_val_loss,
        "pruned_val_loss": pruned_val_loss,
        "loss_increase": loss_increase,
    }
    file_exists = os.path.exists(pruning_csv)
    with open(
        pruning_csv,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return pruned_val_loss, loss_increase


def analyze_pruning_results(
    model,
    val_loader,
    device,
    evaluate_fn,
    criterion,
    task_type,
    csv_path,
    pruning_percentages=range(0, 100, 5),
    random_repetitions=3,
    both_ends=True,
):
    original_val_loss, _ = evaluate_fn(
        model,
        val_loader,
        criterion,
        device,
        task_type,
    )
    methods = ["random", "magnitude", "disparity"]
    disparity_scores = calculate_disparity_scores(
        model,
        both_ends=both_ends,
    )
    for target_pruning in pruning_percentages:
        for method in methods:
            repetitions = random_repetitions if method == "random" else 1
            for _ in range(repetitions):
                masks, _, actual_pruning = pruning(
                    model=model,
                    pruning_type=method,
                    target_pruning=target_pruning,
                    both_ends=both_ends,
                    disparity_scores=(
                        disparity_scores if method == "disparity" else None
                    ),
                )
                pruning_index(
                    model=model,
                    masks=masks,
                    val_loader=val_loader,
                    device=device,
                    evaluate_fn=evaluate_fn,
                    criterion=criterion,
                    task_type=task_type,
                    csv_path=csv_path,
                    pruning_type=method,
                    target_pruning=target_pruning,
                    actual_pruning=actual_pruning,
                    original_val_loss=original_val_loss,
                )


def analyze_partition(weight, epoch, thresholds, csv_path, partition_number):
    weight = weight.detach().cpu()
    for threshold_percentile in thresholds:
        if threshold_percentile is None:
            degree_path = os.path.join(csv_path, "threshold_median")
            clustering_path = os.path.join(csv_path, "threshold_median")
            threshold = torch.median(torch.abs(weight)).item()
        else:
            degree_path = os.path.join(csv_path, f"threshold_{threshold_percentile}")
            clustering_path = os.path.join(
                csv_path, f"threshold_{threshold_percentile}"
            )
            threshold = torch.quantile(
                torch.abs(weight).float(), threshold_percentile / 100.0
            ).item()
        degree_index(weight, epoch, threshold, degree_path, partition_number)
        clustering_index(weight, epoch, threshold, clustering_path, partition_number)


def get_linear_layers(model):
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    if not layers:
        raise ValueError("El modelo no contiene capas nn.Linear.")
    return layers


def analyze_all_partitions(
    model,
    epoch,
    thresholds,
    csv_path,
    backbone_alphas=(0.01,),
    calculate_disparity=False,
    disparity_alphas=(0.05,),
    disparity_both_ends=True,
):
    partitions = [layer for layer in model.net if isinstance(layer, nn.Linear)]
    for partition_number, layer in enumerate(partitions, start=1):
        W = layer.weight
        analyze_partition(W, epoch, thresholds, csv_path, partition_number)
        strength_index(W, epoch, csv_path, partition_number)
        weighted_clustering_index(layer, epoch, csv_path, partition_number)
        entropy_index(W, epoch, csv_path, partition_number)
    if backbone_alphas is not None:
        for alpha in backbone_alphas:
            if not 0 <= alpha <= 1:
                raise ValueError(f"backbone alpha debe estar entre 0 y 1: {alpha}")
            for partition_number, layer in enumerate(partitions, start=1):
                backbone_path = os.path.join(csv_path, f"backbone_alpha_{alpha:g}")
                backbone_index(
                    layer.weight,
                    epoch,
                    alpha,
                    backbone_path,
                    partition_number,
                )
    if calculate_disparity:
        for alpha in disparity_alphas:
            if not 0 < alpha <= 1:
                raise ValueError(f"disparity alpha debe estar en (0, 1]: {alpha}")
            for partition_number, layer in enumerate(partitions, start=1):
                disparity_path = os.path.join(
                    csv_path,
                    f"disparity_alpha_{alpha:g}" f"_both_ends_{disparity_both_ends}",
                )
                disparity_filter_index(
                    fc1=layer,
                    epoch=epoch,
                    alpha=alpha,
                    both_ends=disparity_both_ends,
                    disparity_path=disparity_path,
                    partition_number=partition_number,
                )
