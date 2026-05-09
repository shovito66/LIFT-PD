# fixmatch_liftpd.py  ── fully revised
# -----------------------------------------------------------
# PyTorch implementation of a FixMatch‑style semi‑supervised
# learning pipeline for LIFT‑PD binary FoG classification on
# 3‑axis accelerometer windows (shape : N × 192 × 3).
#
# Highlights
# ----------
# • Same 1‑D CNN + MLP backbone you already use.
# • Weak + strong time‑series augmentations.
# • Confidence‑filtered pseudo‑labels (τ = 0.95).
# • Handles any incoming tensor shapes (C × L or B × C × L) so you
#   won’t hit the “not enough values to unpack” bug again.
# -----------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import math
import random
from pathlib import Path
from typing import Tuple, Callable, Optional, Sequence, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, RandomSampler
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)


from data.utilities import export_CSV
# -----------------------------
# 1.  Model (same as before)
# -----------------------------

class Supervised1D(nn.Module):
    """1‑D CNN encoder + MLP classifier (sigmoid output)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)  # halve sequence length
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.gap = nn.AdaptiveAvgPool1d(1)  # global avg pool
        self.fc1 = nn.Linear(256, 128)
        self.drop = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x shape: (B, C, L)"""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.gap(x).squeeze(-1)  # -> (B, 256)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.out(x)).squeeze(-1)  # -> (B,)
        return x


def identify_fog_episodes(Y_test):
    """
    This function identifies the TRUE fog episodes from the test data--> Ground truth Y_test
    Args:
    Y_test: test data labels
    Returns:
    fog_episodes: list of tuples (start, end) of fog episodes
    """
    fog_episodes = []
    start_idx = None

    for i, label in enumerate(Y_test):

        if label == 1 and start_idx is None:
            start_idx = i  # Start of a new FOG episode
        elif label == 0 and start_idx is not None:
            fog_episodes.append((start_idx, i - 1))  # End of the current FOG episode
            start_idx = None

    if start_idx is not None:  # If the last window is a FOG episode
        fog_episodes.append((start_idx, len(Y_test) - 1))

    return fog_episodes



def calculate_detection_performance(y_test, y_pred, fog_episodes):
    """
    This function calculates the detection performance of the model
    Args:
    y_test: test data labels
    y_pred: predicted labels
    fog_episodes: list of tuples (start, end) of fog episodes
    Returns:
    percent_detected_episodes: percentage of detected episodes
    percent_detected_windows: percentage of detected windows in the fog episodes
    episode_details: list of dictionaries containing details for each episode
    """
    detected_episodes = 0
    total_fog_windows = 0
    detected_fog_windows = 0
    episode_details = []  # To store details for each episode
    latencies = []  # To store latencies for each episode

    for start, end in fog_episodes:
        episode_labels = y_test[start:end + 1]
        episode_predictions = y_pred[start:end + 1]

        episode_total_windows = len(episode_labels)

        episode_detected_windows = sum(episode_predictions)

        total_fog_windows += episode_total_windows

        detected_fog_windows += episode_detected_windows

        # Calculate latency (difference between actual start and first detected within the episode)
        first_detection_index = next((i for i, x in enumerate(episode_predictions) if x), None)
        if first_detection_index is not None:
            latency = first_detection_index  # Latency in terms of index difference from start
            # detected_episodes += 1
        else:
            latency = None  # No detection within the episode

        if episode_detected_windows > 0:  # If at least one window in the episode is detected
            is_current_episode_detected = 1
            detected_episodes += 1
        else:
            is_current_episode_detected = 0

        # percentage of detected windows in the current episode
        percentage_detected_windows = (episode_detected_windows / episode_total_windows) * 100

        # Store details for this episode
        episode_details.append({
            'latency': latency,
            'total_Fog_windows': episode_total_windows,
            'detected_Fog_windows': episode_detected_windows,
            'percentages_detected_windows': percentage_detected_windows,
            'start_idx': start,
            'end_idx': end,
            'is_detected': is_current_episode_detected,

        })

    sensitivity_in_totalFog_episodes = detected_episodes / len(fog_episodes) if len(fog_episodes) > 0 else 0
    sensitivity_in_totalFog_windows = detected_fog_windows / total_fog_windows if total_fog_windows > 0 else 0

    percent_detected_episodes = (detected_episodes / len(fog_episodes)) * 100
    percent_detected_windows = (detected_fog_windows / total_fog_windows) * 100

    return percent_detected_episodes, percent_detected_windows, episode_details, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows



def identify_false_fog_episodes(y_test, y_pred):
    """
    This function identifies the false fog episodes from the test data Y_test and predicted labels y_pred
    Args:
    y_test: test data labels
    y_pred: predicted labels
    Returns:
    false_fog_episodes: list of tuples (start, end) of false fog episodes
    """
    false_fog_episodes = []
    start_idx = None
    for i, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
        # Start of a falsely predicted FOG episode
        if true_label == 0 and pred_label == 1 and start_idx is None:
            start_idx = i
        # End of the false FOG episode
        elif (true_label == 1 or pred_label == 0) and start_idx is not None:
            false_fog_episodes.append((start_idx, i - 1))
            start_idx = None
    # Handle case where the last window is part of a false FOG episode
    if start_idx is not None:
        false_fog_episodes.append((start_idx, len(y_pred) - 1))
    return false_fog_episodes


def calculate_FalseFoG_distances_to_true_fog(false_fog_episodes, true_fog_episodes):
    false_fog_details = []

    for false_start, false_end in false_fog_episodes:
        episode_details = {'false_start': false_start, 'false_end': false_end}

        # Calculate distances to previous and next true FOG episodes
        previous_true_episodes = [end for start, end in true_fog_episodes if end < false_start]
        next_true_episodes = [start for start, end in true_fog_episodes if start > false_end]

        distance_to_previous = false_start - max(previous_true_episodes) - 1 if previous_true_episodes else None
        distance_to_next = min(next_true_episodes) - false_start - 1 if next_true_episodes else None

        episode_details['distance_to_previous'] = distance_to_previous
        episode_details['distance_to_next'] = distance_to_next

        # Determine which distance is smaller and add to episode_details
        if distance_to_previous is not None and distance_to_next is not None:
            closest_distance = min(distance_to_previous, distance_to_next)
            closest_to = 'previous' if closest_distance == distance_to_previous else 'next'
        elif distance_to_previous is not None:
            closest_distance = distance_to_previous
            closest_to = 'previous'
        elif distance_to_next is not None:
            closest_distance = distance_to_next
            closest_to = 'next'
        else:
            closest_distance = None
            closest_to = None

        episode_details['closest_distance'] = closest_distance
        episode_details['closest_to'] = closest_to

        false_fog_details.append(episode_details)

    return false_fog_details

# -----------------------------------------
# 2.  Time‑series augmentation utilities
# -----------------------------------------

def _force_cl(x: torch.Tensor) -> torch.Tensor:
    """Ensure x is (C, L) – move batch dim out of the way if present."""
    if x.ndim == 3:
        # (B, C, L) → first sample only
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f"Augmentation got tensor with wrong dims: {x.shape}")
    return x


# ---------- weak -------------

def weak_augment(x: torch.Tensor, sigma: float = 0.01) -> torch.Tensor:
    """Light jitter – small Gaussian noise."""
    x = _force_cl(x)
    return x + sigma * torch.randn_like(x)


# ---------- strong -------------

def jitter(x: torch.Tensor, sigma: float = 0.02) -> torch.Tensor:
    return x + sigma * torch.randn_like(x)


def scaling(x: torch.Tensor, sigma: float = 0.1) -> torch.Tensor:
    factor = 1.0 + torch.randn((x.size(0), 1), device=x.device) * sigma
    return x * factor


def permutation(x: torch.Tensor, n_segments: int = 4) -> torch.Tensor:
    c, l = x.shape
    seg_length = l // n_segments
    segments = [x[:, i * seg_length:(i + 1) * seg_length] for i in range(n_segments)]
    random.shuffle(segments)
    return torch.cat(segments, dim=1)


def cropping(x: torch.Tensor, crop_ratio: float = 0.9) -> torch.Tensor:
    c, l = x.shape
    crop_len = int(l * crop_ratio)
    start = random.randint(0, l - crop_len)
    crop = x[:, start:start + crop_len]
    # linear stretch back to original length
    crop = F.interpolate(crop.unsqueeze(0), size=l, mode="linear", align_corners=False)
    return crop.squeeze(0)


def strong_augment(x: torch.Tensor) -> torch.Tensor:
    x = _force_cl(x)
    # Compose several strong transforms
    x = jitter(x)
    x = scaling(x)
    if random.random() < 0.5:
        x = permutation(x)
    else:
        x = cropping(x)
    return x


# ------------------------------------------------
# 3.  Dataset wrappers (labeled / unlabeled)
# ------------------------------------------------

class LabeledDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # X: (N, L, C)  → torch (N, C, L)
        self.X = torch.tensor(X, dtype=torch.float32).permute(0, 2, 1)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class UnlabeledDataset(Dataset):
    def __init__(self, X: np.ndarray, weak_aug: Callable, strong_aug: Callable):
        self.X = torch.tensor(X, dtype=torch.float32).permute(0, 2, 1)
        self.weak_aug = weak_aug
        self.strong_aug = strong_aug

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        x_w = self.weak_aug(x.clone())
        x_s = self.strong_aug(x.clone())
        return x_w, x_s


# ------------------------------------------------
# 4.  FixMatch training loop
# ------------------------------------------------

def train_fixmatch(
        model: nn.Module,
        labeled_loader: DataLoader,
        unl_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        epochs: int = 3,
        tau: float = 0.95,
        lambda_u: float = 1.0,
):
    model.to(device)
    criterion = nn.BCELoss()
    for epoch in range(epochs):
        model.train()
        total_sup, total_unsup, n_batches = 0.0, 0.0, 0
        labeled_iter = iter(labeled_loader)
        unl_iter = iter(unl_loader)
        steps = max(len(labeled_loader), len(unl_loader))
        for _ in range(steps):
            try:
                x_l, y_l = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                x_l, y_l = next(labeled_iter)
            try:
                x_w, x_s = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unl_loader)
                x_w, x_s = next(unl_iter)

            x_l, y_l = x_l.to(device), y_l.to(device)
            x_w, x_s = x_w.to(device), x_s.to(device)

            # --- supervised loss ---
            preds_l = model(x_l)
            loss_sup = criterion(preds_l, y_l)

            # --- unsupervised consistency loss ---
            with torch.no_grad():
                probs_w = model(x_w)
                max_probs, pseudo_labels = torch.max(torch.stack([1 - probs_w, probs_w], dim=-1), dim=-1)
                mask = (max_probs >= tau).float()
                pseudo_labels = pseudo_labels.float()  # 0 or 1
            preds_s = model(x_s)
            loss_unsup_raw = criterion(preds_s, pseudo_labels)
            loss_unsup = (loss_unsup_raw * mask).mean() if mask.sum() > 0 else torch.tensor(0.0, device=device)

            # --- total ---
            loss = loss_sup + lambda_u * loss_unsup
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_sup += loss_sup.item()
            total_unsup += loss_unsup.item()
            n_batches += 1

        print(
            f"Epoch {epoch + 1:02d} | Supervised loss: {total_sup / n_batches:.4f} | "
            f"Unsupervised loss: {total_unsup / n_batches:.4f}"
        )


# ------------------------------------------------
# 5.  Evaluation helper
# ------------------------------------------------
def evaluate(
        model: nn.Module, loader: DataLoader, device: torch.device
):
    """Return Accuracy, AUC, Precision, Recall, Specificity, and F1."""
    model.eval()
    y_true, y_pred_prob = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = model(x)
            y_true.extend(y.numpy())
            y_pred_prob.extend(preds.cpu().numpy())
    y_true = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred_bin = (y_pred_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred_bin)
    precision = precision_score(y_true, y_pred_bin, zero_division=0)
    recall = recall_score(y_true, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true, y_pred_bin, zero_division=0)

    cm = confusion_matrix(y_true, y_pred_bin)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp + 1e-8)

    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = float("nan")  # Undefined when only one class present

    var_dict = {
        "accuracy": acc,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }

    return var_dict, y_pred_bin


def load_data_from_storage(x_train, y_train, x_test, y_test):
    X_labeled, X_unlabeled, Y_labeled, _ = train_test_split(
        x_train, y_train,
        train_size=0.40,  # 40 % → labelled
        stratify=y_train,
        # random_state=42
    )

    return X_labeled, X_unlabeled, Y_labeled, x_test, y_test
    # split train into labeled and unlabeled
    # X_labeled, X_temp, Y_labeled, Y_temp = train_test_split(
    #     x_train, y_train,
    #     train_size=0.40,  # 40 % → labelled
    #     stratify=y_train,
    #     random_state=42
    # )
    #
    # # ② split the 60 % that’s in X_temp: 70 % unlabeled, 30 % validation
    # X_unlabeled, X_val, _, Y_val = train_test_split(
    #     X_temp, Y_temp,
    #     test_size=0.30,  # 30 % of X_temp → validation
    #     stratify=Y_temp,
    #     random_state=42
    # )


def get_device():
    """
    Get the best available device (MPS for Apple Silicon, CUDA for NVIDIA, or CPU).

    Returns:
        torch.device: The selected device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        print(f"✓ Using CUDA: {device_name}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"✓ Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print(f"✓ Using CPU")

    return device

def run_semi_supervised_pipeline(x_train, y_train_fog, x_test, y_test,
                                 environment, output_dir):
    Y_test_fog = y_test.copy()
    fog_episodes = identify_fog_episodes(Y_test_fog)

    results_semiSup = []
    average_result = []

    train_index = environment['train_index']
    train_index = environment['train_index']
    model_export_dir = f'{output_dir}/saved_models'
    episodes_csv_export_dir = f'{output_dir}/episodes_csv'

    for exp_no in range(3):
        X_l, X_u, y_l, X_test, y_test = load_data_from_storage(x_train, y_train_fog, x_test, y_test)

        labeled_ds = LabeledDataset(X_l, y_l)
        unlabeled_ds = UnlabeledDataset(X_u, weak_augment, strong_augment)
        test_ds = LabeledDataset(X_test, y_test)

        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # use mps for mac or cuda or else cpu
        device = get_device()


        model = Supervised1D(in_channels=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        epoch_no = 2
        batch_size = 64


        labeled_loader = DataLoader(labeled_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        unl_loader = DataLoader(unlabeled_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        train_fixmatch(model, labeled_loader, unl_loader, optimizer,
            device, epochs=epoch_no, tau=0.90, lambda_u=0.95)

        metric, y_pred_ssl = evaluate(model, test_loader, device)



        # Assume `model` is your nn.Module
        weights_file = Path(f'{model_export_dir}/semi-G{train_index + 1}-expNo{exp_no + 1}.pt')

        torch.save(model.state_dict(), weights_file)

        # print(f"Test Accuracy: {acc:.3f} | AUC: {auc:.3f}")
        # print(metric)
        print(f"Test Accuracy: {metric['accuracy']}, Precision: {metric['precision']}, Recall: {metric['recall']}")
        results_semiSup.append({
            'group_no': train_index + 1,
            'Experiment_No': exp_no,  # mask_all_axis
            'precision': metric['precision'],
            'recall': metric['recall'],
            'f_1': metric['f1'],
            'specificity': metric['specificity'],
            'accuracy': metric['accuracy'],
            'Train_Epoch-Batch': f"{epoch_no}-{batch_size}",  # pre-fine EPOCH, pre-fine- Batch
        })

        percent_detected_episodes, percent_detected_windows, episode_details_semiSup, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(
            Y_test_fog, y_pred_ssl, fog_episodes)
        false_fog_episodes_ssl = identify_false_fog_episodes(Y_test_fog, y_pred_ssl)
        false_fog_details_semiSup = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_ssl, fog_episodes)
        average_result.append({
            'method': 'Semi-Supervised',
            'group': train_index + 1,
            'Experiment Trial': exp_no + 1,
            'percent_detected_episodes': percent_detected_episodes,
            'percent_detected_windows': percent_detected_windows,
            'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
            'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
        })

        export_CSV(false_fog_details_semiSup, f'semiSup-FalseFoGDetails-G{train_index + 1}-expNo_{exp_no + 1}',
                   episodes_csv_export_dir)
        export_CSV(episode_details_semiSup, f'semiSup-EpisodeDetails_G{train_index + 1}-expNo{exp_no + 1}',
                   episodes_csv_export_dir)

    export_CSV(results_semiSup, f'G{train_index + 1}-semiSup', output_dir)



