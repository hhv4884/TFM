import torch
import torch.nn as nn
import torch.optim as optim
import os
import csv
import copy
from metrics.csv_utils import update_csv_epoch_info


def prepare_targets(y, task_type, device):
    y = y.to(device)
    if task_type == "classification":
        return y.long().view(-1)
    elif task_type == "regression":
        return y.float()
    else:
        raise ValueError(f"Tarea desconocida: {task_type}")


def train_epoch(model, train_loader, criterion, optimizer, device, task_type):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = prepare_targets(y_batch, task_type, device)
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        batch_size = y_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        if task_type == "classification":
            predictions = outputs.argmax(dim=1)
            total_correct += (predictions == y_batch).sum().item()
    train_loss = total_loss / total_samples
    if task_type == "classification":
        train_metric = 100.0 * total_correct / total_samples
    # es un problema de regresión
    else:
        train_metric = None
    return train_loss, train_metric


def evaluate_model(model, loader, criterion, device, task_type):
    model.eval()
    total_loss = 0.0
    correct = 0
    n_samples = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = prepare_targets(y, task_type, device)
            outputs = model(x)
            loss = criterion(outputs, y)
            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            n_samples += batch_size
            if task_type == "classification":
                correct += (outputs.argmax(dim=1) == y).sum().item()
    average_loss = total_loss / n_samples
    if task_type == "classification":
        metric = 100.0 * correct / n_samples
    # es un problema de regresión
    else:
        metric = None
    return average_loss, metric


def train_model(
    model,
    train_loader,
    val_loader,
    csv_path,
    device,
    epochs,
    thresholds,
    backbone_alphas=(0.01,),
    calculate_disparity=False,
    disparity_alphas=(0.05,),
    disparity_both_ends=True,
    task_type="regression",
):
    model.to(device)
    if task_type == "classification":
        criterion = nn.CrossEntropyLoss()
    elif task_type == "regression":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Tarea desconocida: {task_type}")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = copy.deepcopy(model.state_dict())
    epoch_0_train_loss, epoch_0_train_metric = evaluate_model(
        model, train_loader, criterion, device, task_type
    )
    epoch_0_val_loss, epoch_0_val_metric = evaluate_model(
        model, val_loader, criterion, device, task_type
    )
    best_val_loss = epoch_0_val_loss
    best_epoch = 0
    update_csv_epoch_info(
        model,
        0,
        epoch_0_train_loss,
        epoch_0_train_metric,
        epoch_0_val_loss,
        epoch_0_val_metric,
        csv_path,
        thresholds,
        backbone_alphas,
        calculate_disparity,
        disparity_alphas,
        disparity_both_ends,
    )
    for epoch in range(epochs):
        train_loss, train_metric = train_epoch(
            model, train_loader, criterion, optimizer, device, task_type
        )
        val_loss, val_metric = evaluate_model(
            model, val_loader, criterion, device, task_type
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
        update_csv_epoch_info(
            model,
            epoch + 1,
            train_loss,
            train_metric,
            val_loss,
            val_metric,
            csv_path,
            thresholds,
            backbone_alphas,
            calculate_disparity,
            disparity_alphas,
            disparity_both_ends,
        )
        scheduler.step()
    model.load_state_dict(best_model_state)
    os.makedirs(csv_path, exist_ok=True)
    best_epoch_path = os.path.join(
        csv_path,
        "best_epoch_info.csv",
    )
    with open(
        best_epoch_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["best_epoch", "best_val_loss"])
        writer.writerow([best_epoch, best_val_loss])
    return csv_path
