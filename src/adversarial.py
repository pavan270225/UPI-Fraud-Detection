"""
Adversarial Robustness Module for UPI Fraud Detection

Tests evasion attacks (fraudster knows model) and implements adversarial training.
Supports:
- FGSM (Fast Gradient Sign Method)
- PGD (Projected Gradient Descent)
- Boundary Attack
- Adversarial training with robust loss
"""

import warnings

warnings.filterwarnings('ignore')

import json
from pathlib import Path
from typing import Any

import numpy as np

# Conditional PyTorch import
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    import types
    torch = types.SimpleNamespace()  # type: ignore[assignment,misc]
    nn = types.SimpleNamespace()  # type: ignore[assignment,misc]
    F = types.SimpleNamespace()  # type: ignore[assignment,misc]

try:
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class AdversarialAttacker:
    """
    Generates adversarial examples for evasion attacks on fraud detection models.

    Supports both white-box (gradient-based) and black-box (query-based) attacks.
    """

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        categorical_features: list[str] | None = None,
        feature_bounds: dict[str, tuple[float, float]] | None = None,
        device: str = "cpu"
    ):
        """
        Initialize attacker.

        Args:
            model: Trained model (sklearn, xgboost, lightgbm, or torch)
            feature_names: List of feature names in order
            categorical_features: List of categorical feature names (not perturbed)
            feature_bounds: Dict mapping feature -> (min, max) for valid ranges
            device: 'cpu' or 'cuda'
        """
        self.model = model
        self.feature_names = feature_names
        self.categorical_features: list[str] = list(categorical_features or [])
        self.feature_bounds = feature_bounds or {}
        self.device = device
        self._setup_model()

    def _setup_model(self):
        """Convert model to differentiable form if needed."""
        self.is_torch = hasattr(self.model, 'parameters') and TORCH_AVAILABLE
        self.is_sklearn = SKLEARN_AVAILABLE and hasattr(self.model, 'predict_proba')

        if self.is_torch:
            self.model.eval()
            self.model.to(self.device)

    def _get_gradients(self, X: np.ndarray, target_class: int = 1) -> np.ndarray:
        """Compute gradients of loss w.r.t input for white-box attacks."""
        if not self.is_torch:
            raise ValueError("Gradient-based attacks require PyTorch model")

        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device, requires_grad=True)

        # Forward pass
        logits = self.model(X_tensor)

        if logits.dim() == 2 and logits.shape[1] == 1:
            # Binary classification: single logit output
            # probs shape: (batch, 1) -> sigmoid gives probability of class 1
            probs_class1 = torch.sigmoid(logits).squeeze(-1)  # (batch,)
            # For targeted attack: if target_class=1 (make fraud), we want to INCREASE prob of class 1
            # Loss = -log(p_target) so gradients push towards target class
            if target_class == 1:
                loss = -torch.log(probs_class1 + 1e-8).mean()
            else:
                # target_class == 0: make it look legitimate (decrease prob of class 1)
                loss = -torch.log(1 - probs_class1 + 1e-8).mean()
        else:
            # Multi-class: logits shape (batch, n_classes)
            probs = F.softmax(logits, dim=1)
            loss = -torch.log(probs[:, target_class] + 1e-8).mean()

        # Backward pass
        self.model.zero_grad()
        loss.backward()

        return X_tensor.grad.cpu().numpy()

    def fgsm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 0.01,
        target_class: int = 1
    ) -> np.ndarray:
        """
        Fast Gradient Sign Method (FGSM) attack.

        Args:
            X: Input samples (n_samples, n_features)
            y: True labels
            epsilon: Perturbation magnitude
            target_class: Target class for targeted attack (1=fraud)

        Returns:
            Adversarial examples
        """
        if not self.is_torch:
            # For sklearn models, use finite differences approximation
            return self._fgsm_blackbox(X, y, epsilon, target_class)

        X_adv = X.copy()
        gradients = self._get_gradients(X_adv, target_class)

        # FGSM: x_adv = x + epsilon * sign(grad)
        perturbation = epsilon * np.sign(gradients)
        X_adv = X_adv + perturbation

        # Clip to valid bounds
        X_adv = self._clip_to_bounds(X_adv)

        # Don't perturb categorical features
        X_adv = self._preserve_categorical(X, X_adv)

        return X_adv

    def pgd(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 0.03,
        alpha: float = 0.01,
        steps: int = 10,
        target_class: int = 1,
        random_start: bool = True
    ) -> np.ndarray:
        """
        Projected Gradient Descent (PGD) attack - stronger iterative attack.

        Args:
            X: Input samples
            y: True labels
            epsilon: Max perturbation (L-inf norm)
            alpha: Step size
            steps: Number of iterations
            target_class: Target class
            random_start: Start from random point in epsilon ball

        Returns:
            Adversarial examples
        """
        if not self.is_torch:
            return self._pgd_blackbox(X, y, epsilon, alpha, steps, target_class)

        X_adv = X.copy()

        if random_start:
            # Random initialization within epsilon ball
            noise = np.random.uniform(-epsilon, epsilon, X_adv.shape)
            X_adv = X_adv + noise
            X_adv = self._clip_to_bounds(X_adv)
            X_adv = self._preserve_categorical(X, X_adv)

        for _ in range(steps):
            gradients = self._get_gradients(X_adv, target_class)
            X_adv = X_adv + alpha * np.sign(gradients)

            # Project back to epsilon ball
            perturbation = X_adv - X
            perturbation = np.clip(perturbation, -epsilon, epsilon)
            X_adv = X + perturbation

            X_adv = self._clip_to_bounds(X_adv)
            X_adv = self._preserve_categorical(X, X_adv)

        return X_adv

    def _fgsm_blackbox(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float,
        target_class: int,
        max_features: int | None = 50,
    ) -> np.ndarray:
        """Black-box FGSM using finite differences (Zeroth-order optimization).

        For efficiency, only perturbs top-k features by model importance
        (if available) or uses SPSA-style simultaneous perturbation.

        Args:
            max_features: Max features to perturb (default 50). If None, all features.
        """
        X_adv = X.copy()
        n_features = X.shape[1]

        # Determine which features to perturb
        feature_indices = list(range(n_features))

        # Skip categorical features
        feature_indices = [i for i in feature_indices
                          if self.feature_names[i] not in self.categorical_features]

        # If model has feature_importances_, use top-k most important features
        if max_features is not None and hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            # Only consider non-categorical features
            valid_importances = [(i, importances[i]) for i in feature_indices]
            valid_importances.sort(key=lambda x: x[1], reverse=True)
            feature_indices = [i for i, _ in valid_importances[:max_features]]
        elif max_features is not None and len(feature_indices) > max_features:
            # Random subset if no importance available
            np.random.shuffle(feature_indices)
            feature_indices = feature_indices[:max_features]

        # Get baseline predictions
        if hasattr(self.model, 'predict_proba'):
            self.model.predict_proba(X)[:, target_class]
        else:
            self.model.predict(X)

        for i in feature_indices:
            # Compute gradient via finite differences
            X_plus = X.copy()
            X_minus = X.copy()

            h = epsilon * 0.1
            X_plus[:, i] += h
            X_minus[:, i] -= h

            X_plus = self._clip_to_bounds(X_plus)
            X_minus = self._clip_to_bounds(X_minus)
            X_plus = self._preserve_categorical(X, X_plus)
            X_minus = self._preserve_categorical(X, X_minus)

            if hasattr(self.model, 'predict_proba'):
                prob_plus = self.model.predict_proba(X_plus)[:, target_class]
                prob_minus = self.model.predict_proba(X_minus)[:, target_class]
            else:
                prob_plus = self.model.predict(X_plus)
                prob_minus = self.model.predict(X_minus)

            grad = (prob_plus - prob_minus) / (2 * h)

            # Apply FGSM step
            perturbation = epsilon * np.sign(grad)
            X_adv[:, i] += perturbation

        X_adv = self._clip_to_bounds(X_adv)
        X_adv = self._preserve_categorical(X, X_adv)

        return X_adv

    def _pgd_blackbox(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float,
        alpha: float,
        steps: int,
        target_class: int
    ) -> np.ndarray:
        """Black-box PGD using finite differences."""
        X_adv = X.copy()

        for step in range(steps):
            # Estimate gradient
            grad = np.zeros_like(X_adv)
            h = alpha * 0.5

            for i in range(X_adv.shape[1]):
                if self.feature_names[i] in self.categorical_features:
                    continue

                X_plus = X_adv.copy()
                X_minus = X_adv.copy()
                X_plus[:, i] += h
                X_minus[:, i] -= h

                X_plus = self._clip_to_bounds(X_plus)
                X_minus = self._clip_to_bounds(X_minus)
                X_plus = self._preserve_categorical(X, X_plus)
                X_minus = self._preserve_categorical(X, X_minus)

                if hasattr(self.model, 'predict_proba'):
                    prob_plus = self.model.predict_proba(X_plus)[:, target_class]
                    prob_minus = self.model.predict_proba(X_minus)[:, target_class]
                else:
                    prob_plus = self.model.predict(X_plus)
                    prob_minus = self.model.predict(X_minus)

                grad[:, i] = (prob_plus - prob_minus) / (2 * h)

            # PGD step
            X_adv = X_adv + alpha * np.sign(grad)

            # Project
            perturbation = X_adv - X
            perturbation = np.clip(perturbation, -epsilon, epsilon)
            X_adv = X + perturbation

            X_adv = self._clip_to_bounds(X_adv)
            X_adv = self._preserve_categorical(X, X_adv)

        return X_adv

    def boundary_attack(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_class: int = 0,
        max_queries: int = 10000,
        spherical_step: float = 0.01,
        source_step: float = 0.01,
        step_adaptation: float = 1.5
    ) -> np.ndarray:
        """
        Boundary Attack (decision-based black-box attack).
        Only needs model predictions, not probabilities or gradients.

        Args:
            X: Input samples (fraud samples to make look legitimate)
            y: True labels (should be 1=fraud)
            target_class: Target class (0=legitimate)
            max_queries: Maximum model queries
            spherical_step: Step size for spherical walk
            source_step: Step size towards source
            step_adaptation: Adaptation factor for steps

        Returns:
            Adversarial examples that are classified as target_class
        """
        X_adv = X.copy()
        n_samples = X.shape[0]

        # Find initial adversarial examples (legitimate samples)
        if hasattr(self.model, 'predict_proba'):
            self.model.predict_proba(X)[:, target_class] > 0.5
        else:
            self.model.predict(X) == target_class

        # For each sample, find closest point on decision boundary
        for i in range(n_samples):
            if y[i] == target_class:
                continue  # Already target class

            # This is a simplified boundary attack
            # In practice, use foolbox or similar library
            queries = 0
            current = X_adv[i:i+1].copy()

            # Move towards legitimate region
            while queries < max_queries:
                # Random spherical step
                direction = np.random.randn(1, X.shape[1])
                direction = direction / (np.linalg.norm(direction) + 1e-8)

                candidate = current + spherical_step * direction
                candidate = self._clip_to_bounds(candidate)
                candidate = self._preserve_categorical(X[i:i+1], candidate)

                if hasattr(self.model, 'predict_proba'):
                    pred = self.model.predict_proba(candidate)[:, target_class] > 0.5
                else:
                    pred = self.model.predict(candidate) == target_class

                queries += 1

                if pred[0]:
                    # Found adversarial, now minimize distance
                    current = candidate
                    break

            X_adv[i] = current[0]

        return X_adv

    def _clip_to_bounds(self, X: np.ndarray) -> np.ndarray:
        """Clip features to valid bounds."""
        X_clipped = X.copy()
        for i, fname in enumerate(self.feature_names):
            if fname in self.feature_bounds:
                min_val, max_val = self.feature_bounds[fname]
                X_clipped[:, i] = np.clip(X_clipped[:, i], min_val, max_val)
        return X_clipped

    def _preserve_categorical(self, X_orig: np.ndarray, X_adv: np.ndarray) -> np.ndarray:
        """Preserve original categorical feature values."""
        X_result = X_adv.copy()
        for i, fname in enumerate(self.feature_names):
            if fname in self.categorical_features:
                X_result[:, i] = X_orig[:, i]
        return X_result


class AdversarialTrainer:
    """
    Adversarial training for robust fraud detection models.

    Implements adversarial training with PGD adversary (Madry et al. style).
    """

    def __init__(
        self,
        base_model: Any,
        feature_names: list[str],
        categorical_features: list[str] | None = None,
        feature_bounds: dict[str, tuple[float, float]] | None = None,
        device: str = "cpu",
        epsilon: float = 0.03,
        alpha: float = 0.01,
        steps: int = 7
    ):
        """
        Initialize adversarial trainer.

        Args:
            base_model: Base model to train (must be PyTorch module)
            feature_names: Feature names
            categorical_features: Categorical feature names
            feature_bounds: Feature bounds
            device: Training device
            epsilon: PGD epsilon
            alpha: PGD step size
            steps: PGD steps
        """
        if not TORCH_AVAILABLE:
            raise ImportError("Adversarial training requires PyTorch")

        self.base_model = base_model
        self.feature_names = feature_names
        self.categorical_features: list[str] = list(categorical_features or [])
        self.feature_bounds = feature_bounds or {}
        self.device = device
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps

        self.base_model.to(device)
        self.attacker = AdversarialAttacker(
            base_model, feature_names, categorical_features, feature_bounds, device
        )

    def adversarial_loss(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute adversarial loss (robust loss).

        L_adv = max_{||delta||_inf <= epsilon} L(x + delta, y)

        Args:
            X: Input tensor
            y: Labels
            reduction: 'mean' or 'sum'

        Returns:
            Adversarial loss
        """
        self.base_model.eval()

        # Generate adversarial examples
        X_np = X.detach().cpu().numpy()
        y_np = y.detach().cpu().numpy()

        X_adv_np = self.attacker.pgd(
            X_np, y_np,
            epsilon=self.epsilon,
            alpha=self.alpha,
            steps=self.steps,
            target_class=1
        )

        X_adv = torch.tensor(X_adv_np, dtype=torch.float32, device=self.device)

        # Compute loss on adversarial examples
        self.base_model.train()
        logits = self.base_model(X_adv)

        if logits.dim() == 2 and logits.shape[1] == 1:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(), y.float(), reduction=reduction)
        else:
            loss = F.cross_entropy(logits, y.long(), reduction=reduction)

        return loss

    def train_step(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        alpha_clean: float = 1.0,
        alpha_adv: float = 1.0
    ) -> dict[str, float]:
        """
        Single adversarial training step.

        Args:
            X: Clean inputs
            y: Labels
            optimizer: Optimizer
            alpha_clean: Weight for clean loss
            alpha_adv: Weight for adversarial loss

        Returns:
            Dict with loss values
        """
        self.base_model.train()
        optimizer.zero_grad()

        # Clean loss
        logits = self.base_model(X)
        if logits.dim() == 2 and logits.shape[1] == 1:
            clean_loss = F.binary_cross_entropy_with_logits(logits.squeeze(), y.float())
        else:
            clean_loss = F.cross_entropy(logits, y.long())

        # Adversarial loss
        adv_loss = self.adversarial_loss(X, y)

        # Combined loss
        total_loss = alpha_clean * clean_loss + alpha_adv * adv_loss
        total_loss.backward()
        optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'clean_loss': clean_loss.item(),
            'adv_loss': adv_loss.item()
        }

    def evaluate_robustness(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilons: list[float] | None = None
    ) -> dict[str, float]:
        """
        Evaluate model robustness against attacks of varying strength.

        Args:
            X: Test inputs
            y: Test labels
            epsilons: List of epsilon values to test

        Returns:
            Dict with clean accuracy and robust accuracy at each epsilon
        """
        if epsilons is None:
            epsilons = [0.0, 0.01, 0.03, 0.05, 0.1]

        self.base_model.eval()

        # Clean accuracy
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
            logits = self.base_model(X_tensor)
            if logits.dim() == 2 and logits.shape[1] == 1:
                preds = (torch.sigmoid(logits).squeeze() > 0.5).long().cpu().numpy()
            else:
                preds = logits.argmax(dim=1).cpu().numpy()

        clean_acc = (preds == y).mean()

        results = {'clean_accuracy': clean_acc}

        # Robust accuracy at each epsilon
        for eps in epsilons[1:]:  # Skip 0
            attacker = AdversarialAttacker(
                self.base_model, self.feature_names,
                self.categorical_features, self.feature_bounds, self.device
            )

            X_adv = attacker.pgd(
                X, y,
                epsilon=eps,
                alpha=eps/4,
                steps=10,
                target_class=1
            )

            with torch.no_grad():
                X_adv_tensor = torch.tensor(X_adv, dtype=torch.float32, device=self.device)
                logits = self.base_model(X_adv_tensor)
                if logits.dim() == 2 and logits.shape[1] == 1:
                    preds = (torch.sigmoid(logits).squeeze() > 0.5).long().cpu().numpy()
                else:
                    preds = logits.argmax(dim=1).cpu().numpy()

            robust_acc = (preds == y).mean()
            results[f'robust_accuracy_eps_{eps}'] = robust_acc

        return results


def generate_adversarial_fraud_samples(
    X_fraud: np.ndarray,
    feature_names: list[str],
    attack_type: str = 'fgsm',
    model: Any = None,
    **attack_kwargs
) -> np.ndarray:
    """
    Generate adversarial fraud samples that evade detection.

    Args:
        X_fraud: Fraud samples (label=1)
        feature_names: Feature names
        attack_type: 'fgsm', 'pgd', or 'boundary'
        model: Model to attack
        **attack_kwargs: Attack-specific arguments

    Returns:
        Adversarial fraud samples
    """
    if model is None:
        raise ValueError("Model required for adversarial generation")

    attacker = AdversarialAttacker(model, feature_names)
    y_fraud = np.ones(len(X_fraud))

    if attack_type == 'fgsm':
        return attacker.fgsm(X_fraud, y_fraud, **attack_kwargs)
    elif attack_type == 'pgd':
        return attacker.pgd(X_fraud, y_fraud, **attack_kwargs)
    elif attack_type == 'boundary':
        return attacker.boundary_attack(X_fraud, y_fraud, **attack_kwargs)
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")


def evaluate_adversarial_robustness(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    categorical_features: list[str] | None = None,
    feature_bounds: dict[str, tuple[float, float]] | None = None,
    epsilons: list[float] | None = None,
    attack_types: list[str] | None = None
) -> dict[str, Any]:
    """
    Comprehensive adversarial robustness evaluation.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        feature_names: Feature names
        categorical_features: Categorical features
        feature_bounds: Feature bounds
        epsilons: Epsilon values for attacks
        attack_types: Attack types to test

    Returns:
        Dict with robustness metrics
    """
    if epsilons is None:
        epsilons = [0.01, 0.03, 0.05, 0.1]

    if attack_types is None:
        attack_types = ['fgsm', 'pgd']

    attacker = AdversarialAttacker(
        model, feature_names, categorical_features, feature_bounds
    )

    # Clean predictions
    if hasattr(model, 'predict_proba'):
        clean_probs = model.predict_proba(X_test)[:, 1]
        clean_preds = (clean_probs > 0.5).astype(int)
    else:
        clean_preds = model.predict(X_test)

    clean_accuracy = (clean_preds == y_test).mean()
    clean_auc = None
    try:
        from sklearn.metrics import roc_auc_score
        clean_auc = roc_auc_score(y_test, clean_probs)
    except:
        pass

    results = {
        'clean_accuracy': clean_accuracy,
        'clean_auc': clean_auc,
        'attacks': {}
    }

    # Test each attack type
    for attack_type in attack_types:
        results['attacks'][attack_type] = {}

        for eps in epsilons:
            # Get fraud samples (only attack fraud to make them look legitimate)
            fraud_mask = y_test == 1
            if not fraud_mask.any():
                continue

            X_fraud = X_test[fraud_mask]
            y_fraud = y_test[fraud_mask]

            if attack_type == 'fgsm':
                X_adv = attacker.fgsm(X_fraud, y_fraud, epsilon=eps)
            elif attack_type == 'pgd':
                X_adv = attacker.pgd(X_fraud, y_fraud, epsilon=eps)
            else:
                continue

            # Evaluate on adversarial examples
            if hasattr(model, 'predict_proba'):
                adv_probs = model.predict_proba(X_adv)[:, 1]
                adv_preds = (adv_probs > 0.5).astype(int)
            else:
                adv_preds = model.predict(X_adv)

            # Robust accuracy on fraud samples
            robust_acc = (adv_preds == y_fraud).mean()

            # Attack success rate (fraud classified as legitimate)
            attack_success = (adv_preds == 0).mean()

            results['attacks'][attack_type][f'eps_{eps}'] = {
                'robust_accuracy': robust_acc,
                'attack_success_rate': attack_success,
                'epsilon': eps
            }

    return results


def save_adversarial_report(
    results: dict[str, Any],
    output_path: str
):
    """Save adversarial evaluation report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Adversarial robustness report saved to {output_path}")


# PyTorch-dependent classes (only defined when torch is available)
if TORCH_AVAILABLE:
    class FraudNet(nn.Module):
        """Simple feedforward network for fraud detection with adversarial training."""

        def __init__(self, input_dim: int, hidden_dims: list[int] | None = None, dropout: float = 0.3):
            if hidden_dims is None:
                hidden_dims = [128, 64, 32]
            super().__init__()

            layers = []
            prev_dim = input_dim

            for h_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, h_dim))
                layers.append(nn.BatchNorm1d(h_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                prev_dim = h_dim

            layers.append(nn.Linear(prev_dim, 1))

            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)


    def create_fraud_net(input_dim: int, **kwargs) -> FraudNet:
        """Factory function for FraudNet."""
        return FraudNet(input_dim, **kwargs)


# Export key classes
__all__ = [
    'AdversarialAttacker',
    'AdversarialTrainer',
    'evaluate_adversarial_robustness',
    'generate_adversarial_fraud_samples',
    'save_adversarial_report',
]

if TORCH_AVAILABLE:
    __all__ += ['FraudNet', 'create_fraud_net']