# mean_teacher_fog.py
# -----------------------------------------------------------
# PyTorch implementation of Mean Teacher semi-supervised
# learning pipeline for FoG classification on 3-axis
# accelerometer windows (shape: N × 192 × 3).
#
# Mean Teacher Key Concepts:
# --------------------------
# • Student model: Updated by gradients
# • Teacher model: Exponential Moving Average (EMA) of student weights
# • Consistency loss: Student predictions should match teacher predictions
# • Teacher provides more stable, ensemble-like predictions
# • No confidence thresholding needed (unlike FixMatch)
# -----------------------------------------------------------

from __future__ import annotations
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

from data.utilities import export_CSV


# -----------------------------
# 1. Model Architecture (Same as before)
# -----------------------------

class Supervised1D(nn.Module):
    """1-D CNN encoder + MLP classifier (sigmoid output)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.gap = nn.AdaptiveAvgPool1d(1)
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
        x = self.gap(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.out(x)).squeeze(-1)
        return x


# -----------------------------
# 2. Augmentation Functions
# -----------------------------

def add_gaussian_noise(x: torch.Tensor, std: float = 0.01) -> torch.Tensor:
    """Add Gaussian noise to the signal."""
    noise = torch.randn_like(x) * std
    return x + noise


def time_shift(x: torch.Tensor, max_shift: int = 10) -> torch.Tensor:
    """Randomly shift the signal in time."""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift > 0:
        return torch.cat([x[:, :, -shift:], x[:, :, :-shift]], dim=-1)
    elif shift < 0:
        return torch.cat([x[:, :, -shift:], x[:, :, :-shift]], dim=-1)
    return x


def scale_signal(x: torch.Tensor, scale_range: tuple = (0.9, 1.1)) -> torch.Tensor:
    """Randomly scale the signal magnitude."""
    scale = np.random.uniform(*scale_range)
    return x * scale


def weak_augment(x: torch.Tensor) -> torch.Tensor:
    """Weak augmentation: light noise."""
    x = add_gaussian_noise(x, std=0.005)
    return x


def strong_augment(x: torch.Tensor) -> torch.Tensor:
    """Strong augmentation: noise + shift + scaling."""
    x = add_gaussian_noise(x, std=0.02)
    x = time_shift(x, max_shift=10)
    x = scale_signal(x, scale_range=(0.85, 1.15))
    return x


# -----------------------------
# 3. Dataset Classes
# -----------------------------

class LabeledDataset(Dataset):
    """Dataset for labeled samples."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        if len(self.X.shape) == 2:
            self.X = self.X.unsqueeze(1)
        if self.X.shape[-1] == 3:
            self.X = self.X.permute(0, 2, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class UnlabeledDatasetMeanTeacher(Dataset):
    """Dataset for unlabeled samples - returns original and augmented version."""

    def __init__(self, X: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        if len(self.X.shape) == 2:
            self.X = self.X.unsqueeze(1)
        if self.X.shape[-1] == 3:
            self.X = self.X.permute(0, 2, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        # Return both original (for teacher) and augmented (for student)
        x_student = weak_augment(x.clone())
        x_teacher = x.clone()  # Teacher sees original or very weak augmentation
        return x_student, x_teacher


# -----------------------------
# 4. Mean Teacher Training Function
# -----------------------------

def update_ema_variables(model: nn.Module, ema_model: nn.Module, alpha: float):
    """
    Update teacher (EMA) model parameters using exponential moving average.

    Args:
        model: Student model (current parameters)
        ema_model: Teacher model (EMA parameters)
        alpha: EMA decay rate (typically 0.99 or 0.999)
    """
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)


def consistency_loss(student_pred: torch.Tensor, teacher_pred: torch.Tensor) -> torch.Tensor:
    """
    Mean Squared Error between student and teacher predictions.
    This encourages the student to match the teacher's more stable predictions.
    """
    return F.mse_loss(student_pred, teacher_pred)


def train_mean_teacher(
    student_model: nn.Module,
    teacher_model: nn.Module,
    labeled_loader: DataLoader,
    unlabeled_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 50,
    ema_alpha: float = 0.99,
    consistency_weight: float = 1.0,
    consistency_rampup_epochs: int = 10
):
    """
    Train using Mean Teacher approach.

    Args:
        student_model: Model being trained
        teacher_model: EMA model (teacher)
        labeled_loader: DataLoader for labeled data
        unlabeled_loader: DataLoader for unlabeled data
        optimizer: Optimizer for student model
        device: Device to train on
        epochs: Number of training epochs
        ema_alpha: EMA decay rate (higher = slower teacher update)
        consistency_weight: Weight for consistency loss
        consistency_rampup_epochs: Epochs to ramp up consistency weight
    """
    student_model.to(device)
    teacher_model.to(device)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        student_model.train()
        teacher_model.train()  # Keep dropout layers active but don't update

        total_sup_loss = 0.0
        total_consistency_loss = 0.0
        n_batches = 0

        # Calculate consistency weight rampup
        if epoch < consistency_rampup_epochs:
            current_consistency_weight = consistency_weight * (epoch / consistency_rampup_epochs)
        else:
            current_consistency_weight = consistency_weight

        labeled_iter = iter(labeled_loader)
        unlabeled_iter = iter(unlabeled_loader)
        steps = max(len(labeled_loader), len(unlabeled_loader))

        for step in range(steps):
            # Get labeled batch
            try:
                x_l, y_l = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                x_l, y_l = next(labeled_iter)

            # Get unlabeled batch
            try:
                x_u_student, x_u_teacher = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                x_u_student, x_u_teacher = next(unlabeled_iter)

            x_l, y_l = x_l.to(device), y_l.to(device)
            x_u_student, x_u_teacher = x_u_student.to(device), x_u_teacher.to(device)

            # --- Supervised loss on labeled data ---
            student_pred_labeled = student_model(x_l)
            loss_sup = criterion(student_pred_labeled, y_l)

            # --- Consistency loss on unlabeled data ---
            # Student prediction on augmented data
            student_pred_unlabeled = student_model(x_u_student)

            # Teacher prediction on original data (no gradients)
            with torch.no_grad():
                teacher_pred_unlabeled = teacher_model(x_u_teacher)

            # Consistency loss: student should match teacher
            loss_consistency = consistency_loss(student_pred_unlabeled, teacher_pred_unlabeled)

            # --- Total loss ---
            loss = loss_sup + current_consistency_weight * loss_consistency

            # Backward pass (only updates student)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update teacher model using EMA
            update_ema_variables(student_model, teacher_model, ema_alpha)

            total_sup_loss += loss_sup.item()
            total_consistency_loss += loss_consistency.item()
            n_batches += 1

        avg_sup_loss = total_sup_loss / n_batches
        avg_consistency_loss = total_consistency_loss / n_batches

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Supervised: {avg_sup_loss:.4f} | "
            f"Consistency: {avg_consistency_loss:.4f} | "
            f"Cons. Weight: {current_consistency_weight:.3f}"
        )


# -----------------------------
# 5. Evaluation Function
# -----------------------------

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """Evaluate model and return metrics and predictions."""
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
        auc = float("nan")

    metrics = {
        "accuracy": acc,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }

    return metrics, y_pred_bin


# -----------------------------
# 6. FoG Episode Analysis Functions
# -----------------------------

def identify_fog_episodes(Y_test):
    """Identify TRUE fog episodes from ground truth labels."""
    fog_episodes = []
    start_idx = None

    for i, label in enumerate(Y_test):
        if label == 1 and start_idx is None:
            start_idx = i
        elif label == 0 and start_idx is not None:
            fog_episodes.append((start_idx, i - 1))
            start_idx = None

    if start_idx is not None:
        fog_episodes.append((start_idx, len(Y_test) - 1))

    return fog_episodes


def calculate_detection_performance(y_test, y_pred, fog_episodes):
    """Calculate detection performance metrics."""
    detected_episodes = 0
    total_fog_windows = 0
    detected_fog_windows = 0
    episode_details = []

    for start, end in fog_episodes:
        episode_predictions = y_pred[start:end + 1]
        episode_total_windows = len(episode_predictions)
        episode_detected_windows = sum(episode_predictions)

        total_fog_windows += episode_total_windows
        detected_fog_windows += episode_detected_windows

        # Calculate latency
        first_detection_index = next((i for i, x in enumerate(episode_predictions) if x), None)
        latency = first_detection_index if first_detection_index is not None else None

        is_detected = 1 if episode_detected_windows > 0 else 0
        if is_detected:
            detected_episodes += 1

        percentage_detected_windows = (episode_detected_windows / episode_total_windows) * 100

        episode_details.append({
            'latency': latency,
            'total_Fog_windows': episode_total_windows,
            'detected_Fog_windows': episode_detected_windows,
            'percentages_detected_windows': percentage_detected_windows,
            'start_idx': start,
            'end_idx': end,
            'is_detected': is_detected,
        })

    sensitivity_episodes = detected_episodes / len(fog_episodes) if len(fog_episodes) > 0 else 0
    sensitivity_windows = detected_fog_windows / total_fog_windows if total_fog_windows > 0 else 0

    percent_detected_episodes = (detected_episodes / len(fog_episodes)) * 100 if len(fog_episodes) > 0 else 0
    percent_detected_windows = (detected_fog_windows / total_fog_windows) * 100 if total_fog_windows > 0 else 0

    return (percent_detected_episodes, percent_detected_windows, episode_details,
            sensitivity_episodes, sensitivity_windows)


def identify_false_fog_episodes(y_test, y_pred):
    """Identify false positive FoG episodes."""
    false_fog_episodes = []
    start_idx = None

    for i, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
        if true_label == 0 and pred_label == 1 and start_idx is None:
            start_idx = i
        elif (true_label == 1 or pred_label == 0) and start_idx is not None:
            false_fog_episodes.append((start_idx, i - 1))
            start_idx = None

    if start_idx is not None:
        false_fog_episodes.append((start_idx, len(y_pred) - 1))

    return false_fog_episodes


def calculate_FalseFoG_distances_to_true_fog(false_fog_episodes, true_fog_episodes):
    """Calculate distances from false alarms to true FoG episodes."""
    false_fog_details = []

    for false_start, false_end in false_fog_episodes:
        episode_details = {'false_start': false_start, 'false_end': false_end}

        previous_true_episodes = [end for start, end in true_fog_episodes if end < false_start]
        next_true_episodes = [start for start, end in true_fog_episodes if start > false_end]

        distance_to_previous = false_start - max(previous_true_episodes) - 1 if previous_true_episodes else None
        distance_to_next = min(next_true_episodes) - false_start - 1 if next_true_episodes else None

        episode_details['distance_to_previous'] = distance_to_previous
        episode_details['distance_to_next'] = distance_to_next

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
        episode_details['false_episode_length'] = false_end - false_start + 1

        false_fog_details.append(episode_details)

    return false_fog_details


# -----------------------------
# 7. Data Loading
# -----------------------------

def load_data_from_storage(x_train, y_train, x_test, y_test, label_ratio=0.40):
    """Split training data into labeled and unlabeled portions."""
    X_labeled, X_unlabeled, Y_labeled, _ = train_test_split(
        x_train, y_train,
        train_size=label_ratio,
        stratify=y_train,
    )
    return X_labeled, X_unlabeled, Y_labeled, x_test, y_test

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

# -----------------------------
# 8. Main Pipeline
# -----------------------------

def run_mean_teacher_pipeline(x_train, y_train_fog, x_test, y_test,
                              environment, output_dir):
    """
    Main pipeline to run Mean Teacher semi-supervised learning.
    """
    Y_test_fog = y_test.copy()
    fog_episodes = identify_fog_episodes(Y_test_fog)

    results_mean_teacher = []
    average_result = []

    train_index = environment['train_index']
    model_export_dir = f'{output_dir}/saved_models'
    episodes_csv_export_dir = f'{output_dir}/episodes_csv'

    print("\n" + "="*60)
    print("MEAN TEACHER SEMI-SUPERVISED LEARNING PIPELINE")
    print("="*60 + "\n")

    for exp_no in range(3):
        print(f"\n{'='*60}")
        print(f"Experiment {exp_no + 1}/3")
        print(f"{'='*60}\n")

        # Load and split data
        X_l, X_u, y_l, X_test, y_test = load_data_from_storage(
            x_train, y_train_fog, x_test, y_test, label_ratio=0.40
        )

        print(f"Labeled samples: {len(X_l)}")
        print(f"Unlabeled samples: {len(X_u)}")
        print(f"Test samples: {len(X_test)}\n")

        # Create datasets
        labeled_ds = LabeledDataset(X_l, y_l)
        unlabeled_ds = UnlabeledDatasetMeanTeacher(X_u)
        test_ds = LabeledDataset(X_test, y_test)

        # Setup device and models
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = get_device()
        print(f"Using device: {device}\n")

        # Student model
        student_model = Supervised1D(in_channels=3)

        # Teacher model (copy of student)
        teacher_model = Supervised1D(in_channels=3)
        # Initialize teacher with student weights
        teacher_model.load_state_dict(student_model.state_dict())
        # Teacher doesn't need gradients
        for param in teacher_model.parameters():
            param.requires_grad = False

        optimizer = torch.optim.Adam(student_model.parameters(), lr=1e-3)

        # Training parameters
        epoch_no = 60
        batch_size = 64
        ema_alpha = 0.99  # EMA decay rate
        consistency_weight = 1.0  # Weight for consistency loss

        # Create dataloaders
        labeled_loader = DataLoader(labeled_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        unlabeled_loader = DataLoader(unlabeled_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        print("Training Mean Teacher model...\n")

        # Train using Mean Teacher
        train_mean_teacher(
            student_model, teacher_model,
            labeled_loader, unlabeled_loader,
            optimizer, device,
            epochs=epoch_no,
            ema_alpha=ema_alpha,
            consistency_weight=consistency_weight,
            consistency_rampup_epochs=10
        )

        print("\n" + "-"*60)
        print("Evaluating on test set...")
        print("-"*60 + "\n")

        # Evaluate using teacher model (typically better than student)
        metric_teacher, y_pred_teacher = evaluate(teacher_model, test_loader, device)
        metric_student, y_pred_student = evaluate(student_model, test_loader, device)

        print("Teacher Model Performance:")
        print(f"  Accuracy: {metric_teacher['accuracy']:.4f}")
        print(f"  Precision: {metric_teacher['precision']:.4f}")
        print(f"  Recall: {metric_teacher['recall']:.4f}")
        print(f"  F1-Score: {metric_teacher['f1']:.4f}")
        print(f"  Specificity: {metric_teacher['specificity']:.4f}")
        print(f"  AUC: {metric_teacher['auc']:.4f}\n")

        print("Student Model Performance:")
        print(f"  Accuracy: {metric_student['accuracy']:.4f}")
        print(f"  Precision: {metric_student['precision']:.4f}")
        print(f"  Recall: {metric_student['recall']:.4f}\n")

        # Save models
        teacher_weights_file = Path(f'{model_export_dir}/meanTeacher-Teacher-G{train_index + 1}-ExpNo{exp_no + 1}.pt')
        student_weights_file = Path(f'{model_export_dir}/meanTeacher-Student-G{train_index + 1}-ExpNo{exp_no + 1}.pt')

        torch.save(teacher_model.state_dict(), teacher_weights_file)
        torch.save(student_model.state_dict(), student_weights_file)

        # Use teacher model predictions for results (typically better)
        metric = metric_teacher
        y_pred = y_pred_teacher

        # Store results
        results_mean_teacher.append({
            'group_no': train_index + 1,
            'Experiment_No': exp_no + 1,
            'precision': metric['precision'],
            'recall': metric['recall'],
            'f_1': metric['f1'],
            'specificity': metric['specificity'],
            'accuracy': metric['accuracy'],
            'auc': metric['auc'],
            'Train_Epoch-Batch': f"{epoch_no}-{batch_size}",
            'EMA_alpha': ema_alpha,
            'Consistency_weight': consistency_weight,
        })

        # Calculate FoG detection performance
        (percent_detected_episodes, percent_detected_windows,
         episode_details, sensitivity_episodes, sensitivity_windows) = calculate_detection_performance(
            Y_test_fog, y_pred, fog_episodes
        )

        # Identify false alarms
        false_fog_episodes = identify_false_fog_episodes(Y_test_fog, y_pred)
        false_fog_details = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes, fog_episodes)

        average_result.append({
            'method': 'Mean-Teacher',
            'group': train_index + 1,
            'Experiment Trial': exp_no + 1,
            'percent_detected_episodes': percent_detected_episodes,
            'percent_detected_windows': percent_detected_windows,
            'sensitivity_in_totalFog_episodes': sensitivity_episodes,
            'sensitivity_in_totalFog_windows': sensitivity_windows,
        })

        # Export episode details
        export_CSV(
            false_fog_details,
            f'meanTeacher-FalseFoGDetails-G{train_index + 1}-ExpNo{exp_no + 1}',
            episodes_csv_export_dir
        )
        export_CSV(
            episode_details,
            f'meanTeacher-EpisodeDetails-G{train_index + 1}-ExpNo{exp_no + 1}',
            episodes_csv_export_dir
        )

    # Export final results
    export_CSV(results_mean_teacher, f'G{train_index + 1}-MeanTeacher-Results', output_dir)
    export_CSV(average_result, f'G{train_index + 1}-MeanTeacher-AverageResults', output_dir)

    print("\n" + "="*60)
    print("MEAN TEACHER PIPELINE COMPLETED")
    print("="*60)
    print(f"\nResults saved to: {output_dir}")
    print(f"Models saved to: {model_export_dir}")
    print(f"Episode details saved to: {episodes_csv_export_dir}\n")


# -----------------------------
# 9. Example Usage
# -----------------------------

if __name__ == "__main__":
    print("Mean Teacher Semi-Supervised Learning for FoG Detection")
    print("\nKey Features:")
    print("  • Exponential Moving Average (EMA) teacher model")
    print("  • Consistency regularization without confidence thresholding")
    print("  • Suitable for time-series accelerometer data")
    print("  • More stable than pseudo-labeling approaches")