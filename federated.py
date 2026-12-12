"""
Federated Learning Core for NeuroSono-Net
==========================================
Implements:
  - Algorithm 1: Privacy-Preserving Federated Learning
  - Algorithm 2: Local Model Update with Privacy Preservation
  - Secure aggregation via additive secret sharing  (Eq. 14)
  - Adaptive communication protocol via Fisher Information  (Eqs. 15–18)
  - Convergence analysis utilities

Paper: NeuroSono-Net, CMC 2025
"""

import copy
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .privacy import clip_model_gradients, add_gaussian_noise, PrivacyAccountant

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Algorithm 2: Local model update  (Equations 9–12, 16)
# ---------------------------------------------------------------------------

def local_update(model: nn.Module,
                 dataloader: DataLoader,
                 optimizer: torch.optim.Optimizer,
                 local_epochs: int,
                 clip_norm: float,
                 noise_multiplier: float,
                 fisher_threshold: Optional[float] = None,
                 device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Algorithm 2: Local model update with differential privacy.

    Steps (paper):
      1. Compute multi-scale features (Eq. 2)
      2. Apply attention mechanism (Eqs. 5–7)
      3. Compute cross-entropy loss L_B (Eq. 9)
      4. Compute gradients g = ∇_θ L_B
      5. Clip gradients g = Clip(g, C)  (Eq. 10)
      6. Update θ_i^e ← θ_i^e - η·g
      7. Add DP noise (Eq. 12)
      8. Select important parameters via Fisher threshold (Eq. 16)

    Args:
        model: Local model (copy of global model).
        dataloader: Local institution's DataLoader.
        optimizer: Optimizer (Adam with lr=1e-3).
        local_epochs: E — number of local training epochs.
        clip_norm: Gradient clipping bound C.
        noise_multiplier: DP noise multiplier σ.
        fisher_threshold: τ_t for parameter selection (None = send all).
        device: Torch device string.

    Returns:
        Dict of selected parameter updates (state_dict entries).
    """
    model.train()
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(local_epochs):
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(images)
            loss = criterion(logits, labels)
            # L2 regularization  (Eq. 9)
            l2_reg = sum(p.norm(2) ** 2 for p in model.parameters())
            loss = loss + model._lambda * l2_reg if hasattr(model, '_lambda') else loss
            loss.backward()
            # Gradient clipping  (Eqs. 10–11)
            clip_model_gradients(model, clip_norm)
            optimizer.step()

    # DP noise on parameters after all local epochs  (Eq. 12)
    add_gaussian_noise(model, noise_multiplier, clip_norm)

    # Selective parameter sharing via Fisher threshold  (Eq. 16)
    if fisher_threshold is not None:
        return _select_parameters(model, dataloader, fisher_threshold, device)

    # Return full parameter delta
    return {k: v.cpu() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------
# Fisher Information Matrix — parameter importance  (Equations 15–16)
# ---------------------------------------------------------------------------

def compute_fisher_diagonal(model: nn.Module,
                             dataloader: DataLoader,
                             device: str = "cuda",
                             n_batches: int = 5) -> Dict[str, torch.Tensor]:
    """Approximate diagonal of Fisher Information Matrix (Equation 15).

    F_{i,i} ≈ E[(∂ log p(y|x;θ) / ∂θ_i)²]

    Args:
        model: Trained local model.
        dataloader: Local DataLoader.
        device: Torch device.
        n_batches: Number of batches to approximate expectation.

    Returns:
        Dict mapping parameter name → Fisher diagonal values.
    """
    model.eval()
    model.to(device)
    fisher = {n: torch.zeros_like(p)
              for n, p in model.named_parameters() if p.requires_grad}

    for i, (images, _) in enumerate(dataloader):
        if i >= n_batches:
            break
        images = images.to(device)
        model.zero_grad()
        logits, _ = model(images)
        log_probs = torch.log_softmax(logits, dim=1)
        # Sample log-likelihood gradient
        sampled_labels = torch.multinomial(
            torch.softmax(logits.detach(), dim=1), 1
        ).squeeze(1)
        loss = nn.NLLLoss()(log_probs, sampled_labels)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.data ** 2

    n = min(n_batches, len(dataloader))
    return {k: v / n for k, v in fisher.items()}


def _select_parameters(model: nn.Module, dataloader: DataLoader,
                       threshold: float,
                       device: str) -> Dict[str, torch.Tensor]:
    """Select parameters with Fisher score > τ_t (Equation 16)."""
    fisher = compute_fisher_diagonal(model, dataloader, device)
    selected = {}
    for name, param in model.named_parameters():
        if name in fisher:
            mask = fisher[name] > threshold
            if mask.any():
                selected[name] = param.data.cpu().clone()
    return selected


def adaptive_threshold(tau0: float, beta: float, t: int, T: int) -> float:
    """Compute adaptive threshold τ_t (Equation 17).

    τ_t = τ_0 · exp(−β · t / T)
    """
    import math
    return tau0 * math.exp(-beta * t / T)


def compression_ratio(selected_params: Dict[str, torch.Tensor],
                      total_params: int) -> float:
    """Compute compression ratio ρ_t in percent (Equation 18)."""
    selected_count = sum(v.numel() for v in selected_params.values())
    return (selected_count / total_params) * 100.0


# ---------------------------------------------------------------------------
# Secure aggregation via additive secret sharing  (Equation 14)
# ---------------------------------------------------------------------------

def secure_aggregate(local_updates: List[Dict[str, torch.Tensor]],
                     partition_sizes: List[int]) -> Dict[str, torch.Tensor]:
    """Federated weighted aggregation with simulated secure aggregation (Eq. 14).

    θ^t = Σ_i (n_i / n) · θ_i^t

    In a real deployment this sum is computed via additive secret sharing:
    each institution partitions its update into N random additive shares
    and distributes one share to each peer; the server reconstructs only
    the sum.  Here we simulate the result (the aggregated sum) directly,
    as no real patient data is exchanged in this simulation.

    Adversary model: honest-but-curious server + up to N-1 colluding
    institutions cannot recover any single partition's update.

    Args:
        local_updates: List of state_dict updates from each institution.
        partition_sizes: List of local dataset sizes [n_1, …, n_N].

    Returns:
        Aggregated global state_dict.
    """
    n_total = sum(partition_sizes)
    weights = [n_i / n_total for n_i in partition_sizes]

    aggregated: Dict[str, torch.Tensor] = {}
    for key in local_updates[0].keys():
        stacked = torch.stack([
            weights[i] * local_updates[i][key].float()
            for i in range(len(local_updates))
            if key in local_updates[i]
        ])
        aggregated[key] = stacked.sum(dim=0)
    return aggregated


# ---------------------------------------------------------------------------
# Algorithm 1: Privacy-Preserving Federated Learning  (top-level loop)
# ---------------------------------------------------------------------------

class FederatedTrainer:
    """Algorithm 1 — Privacy-Preserving Federated Learning for NeuroSono-Net.

    Args:
        global_model: Initial global model.
        partition_loaders: DataLoader per institution.
        partition_sizes: Dataset sizes per institution.
        n_rounds: Total federated communication rounds T (default 100).
        local_epochs: Local epochs per round E (default 5).
        lr: Local learning rate η (default 1e-3).
        clip_norm: Gradient clipping C.
        noise_multiplier: DP noise σ (default 1.1).
        epsilon: Privacy budget ε (default 1.0).
        delta: Failure probability δ (default 1e-5).
        tau0: Initial Fisher threshold τ_0.
        beta: Threshold decay β.
        device: Torch device string.
    """

    def __init__(self, global_model: nn.Module,
                 partition_loaders: List[DataLoader],
                 partition_sizes: List[int],
                 n_rounds: int = 100,
                 local_epochs: int = 5,
                 lr: float = 1e-3,
                 clip_norm: float = 1.0,
                 noise_multiplier: float = 1.1,
                 epsilon: float = 1.0,
                 delta: float = 1e-5,
                 tau0: float = 0.01,
                 beta: float = 1.0,
                 device: str = "cuda"):
        self.global_model = global_model
        self.partition_loaders = partition_loaders
        self.partition_sizes = partition_sizes
        self.n_rounds = n_rounds
        self.local_epochs = local_epochs
        self.lr = lr
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        self.tau0 = tau0
        self.beta = beta
        self.device = device
        self.privacy_accountant = PrivacyAccountant(
            target_epsilon=epsilon,
            delta=delta,
            n_samples=sum(partition_sizes),
            batch_size=32,
            noise_multiplier=noise_multiplier,
            local_epochs=local_epochs,
        )
        self.history: List[dict] = []

    def run(self, eval_loader: Optional[DataLoader] = None,
            evaluator=None) -> nn.Module:
        """Execute Algorithm 1.

        Args:
            eval_loader: Optional held-out DataLoader for per-round accuracy.
            evaluator: evaluate.Evaluator instance.

        Returns:
            Final global model after T rounds.
        """
        logger.info("Starting federated training: T=%d rounds, "
                    "N=%d institutions", self.n_rounds, len(self.partition_loaders))

        for t in range(1, self.n_rounds + 1):
            # Adaptive threshold for this round  (Eq. 17)
            tau_t = adaptive_threshold(self.tau0, self.beta, t, self.n_rounds)

            local_updates = []
            for i, loader in enumerate(self.partition_loaders):
                local_model = copy.deepcopy(self.global_model)
                optimizer = torch.optim.Adam(
                    local_model.parameters(),
                    lr=self.lr, betas=(0.9, 0.999)
                )
                update = local_update(
                    model=local_model,
                    dataloader=loader,
                    optimizer=optimizer,
                    local_epochs=self.local_epochs,
                    clip_norm=self.clip_norm,
                    noise_multiplier=self.noise_multiplier,
                    fisher_threshold=tau_t,
                    device=self.device,
                )
                local_updates.append(update)

            # Secure aggregation  (Eq. 14)
            aggregated = secure_aggregate(local_updates, self.partition_sizes)

            # Update global model (merge with aggregated update)
            global_state = self.global_model.state_dict()
            for key in aggregated:
                if key in global_state:
                    global_state[key] = aggregated[key].to(
                        global_state[key].dtype
                    )
            self.global_model.load_state_dict(global_state)

            # Privacy accounting  (Eq. 20)
            eps_spent = self.privacy_accountant.step(n_rounds=1)

            # Logging
            log_entry = {
                "round": t,
                "epsilon_spent": eps_spent,
                "tau_t": tau_t,
            }
            if evaluator is not None and eval_loader is not None:
                metrics = evaluator.evaluate(self.global_model, eval_loader)
                log_entry.update(metrics)
                logger.info("Round %3d | acc=%.4f | ε=%.4f",
                            t, metrics.get("accuracy", 0), eps_spent)
            else:
                logger.info("Round %3d | ε=%.4f", t, eps_spent)

            self.history.append(log_entry)

            if self.privacy_accountant.budget_exhausted:
                logger.warning("Privacy budget exhausted at round %d. "
                               "Stopping.", t)
                break

        logger.info("Federated training complete. "
                    "Final ε=%.4f / budget=%.1f",
                    self.privacy_accountant.epsilon_spent,
                    self.privacy_accountant.target_epsilon)
        return self.global_model
