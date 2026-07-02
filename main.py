
#############################################################################################################
# Vision Transformer model with PyTorch.
#############################################################################################################


import argparse
import datetime
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from torchvision.datasets.mnist import MNIST
from tqdm import tqdm, trange

from model import ViT


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load YAML configuration file from disk.
    """

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            "Create it or pass a valid path."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if not isinstance(config, dict):
        raise ValueError("Invalid config format: top-level YAML object must be a mapping.")

    return config


def get_cfg(config: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """
    Safely resolve nested configuration values.
    """

    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def train_model(config: Optional[Dict[str, Any]] = None):
    """
      - Parse the config file
      - Download the MNIST dataset
      - Train a basic Vision Transformer model
      - Save the model to disk
    """

    # 1. Resolve config values with backwards-compatible defaults.
    n_epochs = int(get_cfg(config, "training", "epochs"))
    lr = float(get_cfg(config, "training", "learning_rate"))
    optimizer_name = str(get_cfg(config, "training", "optimizer", "name"))
    weight_decay = float(get_cfg(config, "training", "optimizer", "weight_decay"))
    loss_name = str(get_cfg(config, "training", "loss"))
    scheduler_name = str(get_cfg(config, "training", "scheduler", "name"))
    scheduler_factor = float(get_cfg(config, "training", "scheduler", "factor"))
    scheduler_patience = int(get_cfg(config, "training", "scheduler", "patience"))
    scheduler_threshold_mode = str(get_cfg(config, "training", "scheduler", "threshold_mode"))
    scheduler_min_lr = float(get_cfg(config, "training", "scheduler", "min_lr"))

    train_batch_size = int(get_cfg(config, "training", "batch_size", "train"))
    val_batch_size = int(get_cfg(config, "training", "batch_size", "val"))
    test_batch_size = int(get_cfg(config, "training", "batch_size", "test"))

    data_root = str(get_cfg(config, "data", "root"))
    train_split_size = int(get_cfg(config, "data", "split", "train"))
    val_split_size = int(get_cfg(config, "data", "split", "val"))
    split_seed = int(get_cfg(config, "data", "split", "seed"))

    chw = tuple(get_cfg(config, "model", "chw"))
    number_of_patches = int(get_cfg(config, "model", "num_patches"))
    num_blocks = int(get_cfg(config, "model", "num_blocks"))
    number_of_heads = int(get_cfg(config, "model", "num_heads"))
    hidden_dim = int(get_cfg(config, "model", "hidden_dim"))
    out_dim = int(get_cfg(config, "model", "out_dim"))

    gpu_id = int(get_cfg(config, "runtime", "gpu_id"))
    if gpu_id == -1:
        device = torch.device("cpu")
    else:
        # Use the specified GPU if available.
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{gpu_id}")
            print(f"  Using GPU: {torch.cuda.get_device_name(gpu_id)} (ID: {gpu_id})")
        else:
            device = torch.device("cpu")

    # Loading MNIST data and converting it to tensors and
    # scale the values accordingly.
    transform = ToTensor()

    train_set = MNIST(root=data_root, train=True, download=True, transform=transform)
    test_set = MNIST(root=data_root, train=False, download=True, transform=transform)

    # Need an option for creating small datasets.
    train_set , val_set = torch.utils.data.random_split(
        train_set, [train_split_size, val_split_size],
        generator=torch.Generator().manual_seed(split_seed)
    )

    # Debug: Reduce the train_set and val_set by using the first X samples.
    if False:
        train_set = torch.utils.data.Subset(train_set, torch.arange(5012))
        val_set = torch.utils.data.Subset(val_set, torch.arange(1024))

    train_loader = DataLoader(train_set, shuffle=True, batch_size=train_batch_size)
    val_loader = DataLoader(val_set, shuffle=False, batch_size=val_batch_size)
    test_loader = DataLoader(test_set, shuffle=False, batch_size=test_batch_size)

    # Construct the Vision Transformer model.
    model = ViT(
        chw=chw,
        num_patches=number_of_patches,
        num_blocks=num_blocks,
        hidden_dim=hidden_dim,
        num_heads=number_of_heads,
        out_dim=out_dim
    ).to(device)

    # Training loop.
    if optimizer_name != "AdamW":
        raise ValueError(
            f"Unsupported optimizer in config: {optimizer_name}. Only AdamW is supported."
        )
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if loss_name != "CrossEntropyLoss":
        raise ValueError(
            f"Unsupported loss in config: {loss_name}. Only CrossEntropyLoss is supported."
        )
    criterion = CrossEntropyLoss()

    # Reduce LR when validation loss stops improving.
    if scheduler_name != "ReduceLROnPlateau":
        raise ValueError(
            f"Unsupported scheduler in config: {scheduler_name}. "
            "Only ReduceLROnPlateau is supported."
        )
    scheduler = ReduceLROnPlateau(
        optimizer,
        factor=scheduler_factor,
        patience=scheduler_patience,
        threshold_mode=scheduler_threshold_mode,
        min_lr=scheduler_min_lr,
    )
    print(f"Base LR: {lr:.4f}")

    for epoch in trange(n_epochs, desc="Training"):

        # Training block.
        model.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1} in training", leave=False):
            x, y = batch
            x, y = x.to(device), y.to(device)
            y_hat = model(x)
            loss = criterion(y_hat, y)

            train_loss += loss.detach().cpu().item() / len(train_loader)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation block.
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                x, y = batch
                x, y = x.to(device), y.to(device)
                y_hat = model(x)
                loss = criterion(y_hat, y)

                val_loss += loss.detach().cpu().item() / len(val_loader)

                val_correct += torch.sum(torch.argmax(y_hat, dim=1) == y).detach().cpu().item()
                val_total += len(x)

        val_acc = (val_correct / val_total) * 100
        print(f"Epoch {epoch + 1}/{n_epochs} train_loss: {train_loss:.4f} val_loss: {val_loss:.4f} val_acc: {val_acc:.2f}%")

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        if lr != current_lr:
            print(f"Current LR: {current_lr:.4f}")
            lr = current_lr

    # Test.
    with torch.no_grad():
        correct, total = 0, 0
        for batch in tqdm(test_loader, desc="Testing"):
            x, y = batch
            x, y = x.to(device), y.to(device)
            y_hat = model(x)
            correct += torch.sum(torch.argmax(y_hat, dim=1) == y).detach().cpu().item()
            total += len(x)

        print("--------------")
        print(f"Test accuracy: {correct / total * 100:.2f}%")


    # Log and save.
    dt = datetime.datetime.now().strftime('%Y%m%d')
    model_name = (
        "model" +
        "_np" + str(number_of_patches) +
        "_nh" + str(number_of_heads) +
        "_hd" + str(hidden_dim) +
        "_ep" + str(n_epochs) + "-" + dt
    )

    # Save model to disk.
    out_path = str(get_cfg(config, "runtime", "output_dir", default="output"))
    if not os.path.exists(out_path):
        os.mkdir(out_path)
    model_path = out_path + "/" + model_name + ".ckpt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")


if __name__ == '__main__':
    """
    Train a Vision Transformer model on the MNIST dataset
    using the specified configuration file.
    """

    print("\t=====\n\tSTART\n\t=====\n")

    # Parse script arguments.
    argument_parser = argparse.ArgumentParser(description="Vision Transformer Training Script")
    argument_parser.add_argument(
        "-c", "--config", type=str, default="config.yaml", help="Path to the YAML config file."
    )
    args = argument_parser.parse_args()

    config: Dict[str, Any] = load_config(args.config)

    # Set seeds for reproducibility.
    np.random.seed(0)
    torch.manual_seed(0)

    # Train the model using the provided configuration.
    train_model(config=config)

    print("\t========\n\tFINISHED\n\t========\n")

    sys.exit(0)
