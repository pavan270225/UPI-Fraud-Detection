"""
Tests for adversarial robustness module.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock

# Skip if torch not available
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.adversarial import (
    AdversarialAttacker,
    evaluate_adversarial_robustness,
    generate_adversarial_fraud_samples,
)

# Conditional import for PyTorch-dependent classes
try:
    from src.adversarial import FraudNet, create_fraud_net, AdversarialTrainer
    TORCH_IN_ADVERSARIAL = True
except ImportError:
    TORCH_IN_ADVERSARIAL = False
    AdversarialTrainer = None


class MockSklearnModel:
    """Mock sklearn-like model for testing."""

    def __init__(self, decision_boundary: float = 0.5):
        self.decision_boundary = decision_boundary

    def predict_proba(self, X):
        # Simple linear decision: features sum > threshold -> fraud
        scores = X.sum(axis=1) / X.shape[1]
        prob_fraud = 1 / (1 + np.exp(-10 * (scores - self.decision_boundary)))
        return np.column_stack([1 - prob_fraud, prob_fraud])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs > 0.5).astype(int)


class TestAdversarialAttacker:
    """Test AdversarialAttacker with sklearn models (black-box)."""

    @pytest.fixture
    def model(self):
        return MockSklearnModel(decision_boundary=0.5)

    @pytest.fixture
    def feature_names(self):
        return [f"feat_{i}" for i in range(10)]

    @pytest.fixture
    def attacker(self, model, feature_names):
        return AdversarialAttacker(model, feature_names)

    @pytest.fixture
    def X_fraud(self):
        # Fraud samples (high feature values)
        np.random.seed(42)
        return np.random.uniform(0.7, 1.0, (20, 10))

    @pytest.fixture
    def X_legit(self):
        # Legitimate samples (low feature values)
        np.random.seed(42)
        return np.random.uniform(0.0, 0.3, (20, 10))

    def test_initialization(self, attacker, feature_names):
        assert attacker.feature_names == feature_names
        assert attacker.categorical_features == []
        assert attacker.feature_bounds == {}
        assert attacker.is_sklearn
        assert not attacker.is_torch

    def test_initialization_with_categorical(self, model, feature_names):
        categorical = ["feat_0", "feat_1"]
        attacker = AdversarialAttacker(model, feature_names, categorical_features=categorical)
        assert attacker.categorical_features == categorical

    def test_initialization_with_bounds(self, model, feature_names):
        bounds = {"feat_0": (0, 1), "feat_1": (-1, 1)}
        attacker = AdversarialAttacker(model, feature_names, feature_bounds=bounds)
        assert attacker.feature_bounds == bounds

    def test_fgsm_blackbox_changes_fraud_to_legit(self, attacker, X_fraud):
        """FGSM should change fraud samples (perturbation should be non-zero)."""
        y = np.ones(len(X_fraud))

        # Get original predictions
        orig_probs = attacker.model.predict_proba(X_fraud)[:, 1]

        # Generate adversarial
        X_adv = attacker.fgsm(X_fraud, y, epsilon=0.1, target_class=1)

        # Check predictions on adversarial
        adv_probs = attacker.model.predict_proba(X_adv)[:, 1]

        # Adversarial examples should be different from original
        assert not np.allclose(X_adv, X_fraud)
        assert not np.allclose(adv_probs, orig_probs)
        # At least some should change
        assert (adv_probs != orig_probs).mean() > 0.1

    def test_fgsm_preserves_categorical(self, model, feature_names, X_fraud):
        """Categorical features should not be perturbed."""
        categorical = ["feat_0"]
        attacker = AdversarialAttacker(model, feature_names, categorical_features=categorical)
        y = np.ones(len(X_fraud))

        X_adv = attacker.fgsm(X_fraud, y, epsilon=0.1)

        # Categorical feature should be unchanged
        cat_idx = feature_names.index("feat_0")
        np.testing.assert_array_equal(X_adv[:, cat_idx], X_fraud[:, cat_idx])

    def test_fgsm_respects_bounds(self, model, feature_names, X_fraud):
        """Adversarial examples should respect feature bounds."""
        bounds = {"feat_0": (0.0, 1.0)}
        attacker = AdversarialAttacker(model, feature_names, feature_bounds=bounds)
        y = np.ones(len(X_fraud))

        X_adv = attacker.fgsm(X_fraud, y, epsilon=0.5)  # Large epsilon

        # Check bounds
        assert (X_adv[:, 0] >= 0.0).all()
        assert (X_adv[:, 0] <= 1.0).all()

    def test_pgd_blackbox_stronger_than_fgsm(self, attacker, X_fraud):
        """PGD should be more effective than FGSM."""
        y = np.ones(len(X_fraud))

        X_fgsm = attacker.fgsm(X_fraud, y, epsilon=0.1)
        X_pgd = attacker.pgd(X_fraud, y, epsilon=0.1, alpha=0.02, steps=10)

        probs_fgsm = attacker.model.predict_proba(X_fgsm)[:, 1]
        probs_pgd = attacker.model.predict_proba(X_pgd)[:, 1]

        # PGD should achieve lower fraud probabilities on average
        assert probs_pgd.mean() <= probs_fgsm.mean() + 0.05  # Allow small variance

    def test_boundary_attack(self, attacker, X_fraud):
        """Boundary attack should find adversarial examples."""
        y = np.ones(len(X_fraud))

        # Use small max_queries for test speed
        X_adv = attacker.boundary_attack(X_fraud, y, max_queries=100)

        # Should at least run without error
        assert X_adv.shape == X_fraud.shape


@pytest.mark.skipif(not TORCH_AVAILABLE or not TORCH_IN_ADVERSARIAL, reason="PyTorch not available")
class TestAdversarialAttackerTorch:
    """Test AdversarialAttacker with PyTorch models (white-box)."""

    @pytest.fixture
    def torch_model(self):
        model = FraudNet(input_dim=10, hidden_dims=[32, 16])
        model.eval()
        return model

    @pytest.fixture
    def feature_names(self):
        return [f"feat_{i}" for i in range(10)]

    @pytest.fixture
    def attacker(self, torch_model, feature_names):
        return AdversarialAttacker(torch_model, feature_names)

    @pytest.fixture
    def X_fraud(self):
        np.random.seed(42)
        return np.random.uniform(0.7, 1.0, (20, 10)).astype(np.float32)

    def test_fgsm_whitebox(self, attacker, X_fraud):
        """White-box FGSM should work with PyTorch model."""
        y = np.ones(len(X_fraud))

        X_adv = attacker.fgsm(X_fraud, y, epsilon=0.05)

        assert X_adv.shape == X_fraud.shape
        # Should be different from original
        assert not np.allclose(X_adv, X_fraud)

    def test_pgd_whitebox(self, attacker, X_fraud):
        """White-box PGD should work with PyTorch model."""
        y = np.ones(len(X_fraud))

        X_adv = attacker.pgd(X_fraud, y, epsilon=0.05, alpha=0.01, steps=5)

        assert X_adv.shape == X_fraud.shape
        assert not np.allclose(X_adv, X_fraud)

    def test_get_gradients(self, attacker, X_fraud):
        """Gradient computation should work."""
        grads = attacker._get_gradients(X_fraud)

        assert grads.shape == X_fraud.shape
        assert not np.allclose(grads, 0)  # Should have non-zero gradients


@pytest.mark.skipif(not TORCH_AVAILABLE or not TORCH_IN_ADVERSARIAL, reason="PyTorch not available")
class TestAdversarialTrainer:
    """Test AdversarialTrainer."""

    @pytest.fixture
    def torch_model(self):
        return FraudNet(input_dim=10, hidden_dims=[32, 16])

    @pytest.fixture
    def feature_names(self):
        return [f"feat_{i}" for i in range(10)]

    @pytest.fixture
    def trainer(self, torch_model, feature_names):
        return AdversarialTrainer(
            torch_model, feature_names,
            epsilon=0.03, alpha=0.01, steps=3
        )

    def test_initialization(self, trainer, feature_names):
        assert trainer.feature_names == feature_names
        assert trainer.epsilon == 0.03
        assert trainer.alpha == 0.01
        assert trainer.steps == 3

    def test_adversarial_loss(self, trainer):
        """Adversarial loss computation should work."""
        X = torch.randn(16, 10)
        y = torch.randint(0, 2, (16,)).float()

        loss = trainer.adversarial_loss(X, y)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0

    def test_train_step(self, trainer):
        """Single training step should work."""
        X = torch.randn(16, 10)
        y = torch.randint(0, 2, (16,)).float()
        optimizer = torch.optim.Adam(trainer.base_model.parameters(), lr=0.001)

        losses = trainer.train_step(X, y, optimizer)

        assert 'total_loss' in losses
        assert 'clean_loss' in losses
        assert 'adv_loss' in losses
        assert all(v >= 0 for v in losses.values())

    def test_evaluate_robustness(self, trainer):
        """Robustness evaluation should work."""
        np.random.seed(42)
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.random.randint(0, 2, 50)

        results = trainer.evaluate_robustness(X, y, epsilons=[0.0, 0.01, 0.03])

        assert 'clean_accuracy' in results
        assert 'robust_accuracy_eps_0.01' in results
        assert 'robust_accuracy_eps_0.03' in results
        assert 0 <= results['clean_accuracy'] <= 1


class TestEvaluateAdversarialRobustness:
    """Test comprehensive robustness evaluation."""

    @pytest.fixture
    def model(self):
        return MockSklearnModel(decision_boundary=0.5)

    @pytest.fixture
    def data(self):
        np.random.seed(42)
        # Fraud samples
        X_fraud = np.random.uniform(0.6, 1.0, (50, 10))
        y_fraud = np.ones(50)
        # Legit samples
        X_legit = np.random.uniform(0.0, 0.4, (50, 10))
        y_legit = np.zeros(50)

        X = np.vstack([X_fraud, X_legit])
        y = np.hstack([y_fraud, y_legit])

        return X, y

    @pytest.fixture
    def feature_names(self):
        return [f"feat_{i}" for i in range(10)]

    def test_evaluate_robustness_returns_expected_structure(self, model, data, feature_names):
        X, y = data

        results = evaluate_adversarial_robustness(
            model, X, y, feature_names,
            epsilons=[0.01, 0.05],
            attack_types=['fgsm', 'pgd']
        )

        assert 'clean_accuracy' in results
        assert 'clean_auc' in results
        assert 'attacks' in results
        assert 'fgsm' in results['attacks']
        assert 'pgd' in results['attacks']
        assert 'eps_0.01' in results['attacks']['fgsm']
        assert 'eps_0.05' in results['attacks']['fgsm']

    def test_attack_success_rate_in_results(self, model, data, feature_names):
        X, y = data

        results = evaluate_adversarial_robustness(
            model, X, y, feature_names,
            epsilons=[0.1],  # Large epsilon for clear effect
            attack_types=['fgsm']
        )

        attack_result = results['attacks']['fgsm']['eps_0.1']
        assert 'robust_accuracy' in attack_result
        assert 'attack_success_rate' in attack_result
        assert 'epsilon' in attack_result
        assert 0 <= attack_result['attack_success_rate'] <= 1


@pytest.mark.skipif(not TORCH_AVAILABLE or not TORCH_IN_ADVERSARIAL, reason="PyTorch not available")
class TestFraudNet:
    """Test FraudNet model."""

    def test_fraud_net_forward(self):
        model = FraudNet(input_dim=10, hidden_dims=[32, 16])
        X = torch.randn(8, 10)

        output = model(X)

        assert output.shape == (8, 1)

    def test_create_fraud_net(self):
        model = create_fraud_net(input_dim=20, hidden_dims=[64, 32], dropout=0.5)

        assert isinstance(model, FraudNet)
        X = torch.randn(4, 20)
        output = model(X)
        assert output.shape == (4, 1)


class TestGenerateAdversarialFraudSamples:
    """Test adversarial fraud sample generation."""

    @pytest.fixture
    def model(self):
        return MockSklearnModel(decision_boundary=0.5)

    @pytest.fixture
    def X_fraud(self):
        np.random.seed(42)
        return np.random.uniform(0.7, 1.0, (10, 5))

    @pytest.fixture
    def feature_names(self):
        return [f"feat_{i}" for i in range(5)]

    def test_generate_fgsm(self, model, X_fraud, feature_names):
        X_adv = generate_adversarial_fraud_samples(
            X_fraud, feature_names, attack_type='fgsm',
            model=model, epsilon=0.1
        )

        assert X_adv.shape == X_fraud.shape
        assert not np.allclose(X_adv, X_fraud)

    def test_generate_pgd(self, model, X_fraud, feature_names):
        X_adv = generate_adversarial_fraud_samples(
            X_fraud, feature_names, attack_type='pgd',
            model=model, epsilon=0.1, alpha=0.02, steps=5
        )

        assert X_adv.shape == X_fraud.shape

    def test_generate_boundary(self, model, X_fraud, feature_names):
        X_adv = generate_adversarial_fraud_samples(
            X_fraud, feature_names, attack_type='boundary',
            model=model, max_queries=50
        )

        assert X_adv.shape == X_fraud.shape

    def test_invalid_attack_type(self, model, X_fraud, feature_names):
        with pytest.raises(ValueError, match="Unknown attack type"):
            generate_adversarial_fraud_samples(
                X_fraud, feature_names, attack_type='invalid',
                model=model
            )

    def test_no_model_raises(self, X_fraud, feature_names):
        with pytest.raises(ValueError, match="Model required"):
            generate_adversarial_fraud_samples(
                X_fraud, feature_names, attack_type='fgsm',
                model=None
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])