import torch
from sklearn.datasets import make_blobs, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader


def generate_synthetic_dataset(
    task,
    n_samples,
    n_features,
    n_classes,
    cluster_std,
    class_sep,
    n_informative,
    n_redundant,
):
    if task == "linear":
        x, y = make_blobs(
            n_samples=n_samples,
            n_features=n_features,
            centers=n_classes,
            cluster_std=cluster_std,
        )
    elif task == "classification":
        x, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            class_sep=class_sep,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_repeated=0,
        )
    else:
        raise ValueError("Task no registrada.")

    return x, y


def generate_teacher_dataset(
    teacher_model,
    n_samples,
    n_features,
    device,
    noise_std=0.0,
):
    teacher_model.eval()
    x = torch.randn(
        n_samples,
        n_features,
        device=device,
    )
    with torch.no_grad():
        outputs = teacher_model(x)
    mean = outputs.mean(dim=0, keepdim=True)
    std = outputs.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    y = (outputs - mean) / std
    if noise_std > 0:
        y = y + torch.randn_like(y) * noise_std

    return x.cpu().numpy(), y.cpu().numpy()


def load_dataset(
    task,
    batch_size,
    n_samples,
    n_features,
    n_classes,
    cluster_std,
    class_sep,
    n_informative,
    n_redundant,
    task_type="regression",
    teacher_model=None,
    device="cpu",
    noise_std=0.0,
):
    if task_type == "classification":
        x, y = generate_synthetic_dataset(
            task,
            n_samples,
            n_features,
            n_classes,
            cluster_std,
            class_sep,
            n_informative,
            n_redundant,
        )
    elif task_type == "regression":
        if teacher_model is None:
            raise ValueError("Se necesita teacher_model para task_type='regression'.")
        x, y = generate_teacher_dataset(
            teacher_model,
            n_samples,
            n_features,
            device,
            noise_std,
        )
    else:
        raise ValueError(f"Origen de dataset desconocido: {task_type}")
    stratify = y if task_type == "classification" else None
    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.20,
        shuffle=True,
        stratify=stratify,
    )
    if task_type == "classification":
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)
    else:
        scaler = None
    x_train = torch.tensor(x_train, dtype=torch.float32)
    x_val = torch.tensor(x_val, dtype=torch.float32)
    if task_type == "classification":
        y_train = torch.tensor(y_train, dtype=torch.long)
        y_val = torch.tensor(y_val, dtype=torch.long)
    else:
        y_train = torch.tensor(y_train, dtype=torch.float32)
        y_val = torch.tensor(y_val, dtype=torch.float32)
    train_dataset = TensorDataset(x_train, y_train)
    val_dataset = TensorDataset(x_val, y_val)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, scaler
