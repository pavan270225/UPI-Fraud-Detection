"""
River-based concept drift detection module for UPI Fraud Detection pipeline.

Implements streaming drift detectors from River library:
- ADWIN: Adaptive Windowing for mean drift
- DDM: Drift Detection Method (error rate based)
- EDDM: Early Drift Detection Method (distance between errors)
- HDDM_A: Hoeffding-based Drift Detection Method (average)
- HDDM_W: Hoeffding-based Drift Detection Method (weighted)
- KSWIN: Kolmogorov-Smirnov Windowing
"""

import json
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings('ignore')

try:
    from river import drift
    from river.drift import ADWIN, KSWIN
    from river.drift.binary import DDM, EDDM
    from river.drift.binary import HDDMA as HDDM_A
    from river.drift.binary import HDDMW as HDDM_W
    RIVER_AVAILABLE = True
except ImportError:
    RIVER_AVAILABLE = False
    drift = None
    ADWIN = DDM = EDDM = HDDM_A = HDDM_W = KSWIN = None


class RiverDriftError(Exception):
    """Raised when River drift detection fails."""


class RiverDriftDetector:
    """
    Wrapper for multiple River drift detectors.

    Supports both:
    - Score-based drift (prediction scores distribution shift)
    - Error-based drift (prediction error rate shift)
    """

    def __init__(
        self,
        detectors: list[str] | None = None,
        score_threshold: float = 0.5,
    ):
        """
        Initialize River drift detectors.

        Args:
            detectors: List of detector names to use.
                Options: 'adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin'
                Default: all available
            score_threshold: Threshold for binary classification (for error-based detectors)
        """
        if not RIVER_AVAILABLE:
            raise RiverDriftError(
                "River library not installed. Run: pip install river"
            )

        self.score_threshold = score_threshold
        self.detector_names = detectors or ['adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin']
        self.detectors: dict[str, Any] = {}
        self.drift_history: list[dict] = {}
        self._initialize_detectors()

    def _initialize_detectors(self) -> None:
        """Initialize all requested detectors."""
        detector_map = {
            'adwin': lambda: ADWIN(),
            'ddm': lambda: DDM(),
            'eddm': lambda: EDDM(),
            'hddm_a': lambda: HDDM_A(),
            'hddm_w': lambda: HDDM_W(),
            'kswin': lambda: KSWIN(),
        }

        for name in self.detector_names:
            name_lower = name.lower()
            if name_lower in detector_map:
                try:
                    self.detectors[name_lower] = detector_map[name_lower]()
                    self.drift_history[name_lower] = []
                except (ImportError, ValueError, TypeError) as e:
                    print(f"Warning: Failed to initialize {name}: {e}")

    def update_score(self, score: float) -> dict[str, bool]:
        """
        Update detectors with a prediction score (for distribution monitoring).

        Args:
            score: Model prediction score (0-1)

        Returns:
            Dict of detector_name -> drift_detected
        """
        results = {}
        for name, detector in self.detectors.items():
            try:
                if name == 'kswin':
                    # KSWIN expects raw values
                    detector.update(score)
                elif name in ['adwin']:
                    # ADWIN monitors mean
                    detector.update(score)
                else:
                    # DDM, EDDM, HDDM are error-based, need binary
                    pred = 1 if score >= self.score_threshold else 0
                    detector.update(pred)
                results[name] = detector.drift_detected
                if detector.drift_detected:
                    self.drift_history[name].append({
                        'type': 'score_drift',
                        'score': score,
                        'detector': name,
                    })
            except (ValueError, AttributeError, TypeError) as e:
                print(f"Warning: Detector {name} update failed: {e}")
                results[name] = False
        return results

    def update_prediction(self, prediction: int, true_label: int) -> dict[str, bool]:
        """
        Update error-based detectors with prediction and true label.

        Args:
            prediction: Model prediction (0 or 1)
            true_label: True label (0 or 1)

        Returns:
            Dict of detector_name -> drift_detected
        """
        error = 1 if prediction != true_label else 0
        results = {}
        for name, detector in self.detectors.items():
            try:
                if name in ['ddm', 'eddm', 'hddm_a', 'hddm_w']:
                    detector.update(error)
                    results[name] = detector.drift_detected
                    if detector.drift_detected:
                        self.drift_history[name].append({
                            'type': 'error_drift',
                            'prediction': prediction,
                            'true_label': true_label,
                            'error': error,
                            'detector': name,
                        })
                else:
                    # ADWIN, KSWIN don't use error directly
                    results[name] = False
            except (ValueError, AttributeError, TypeError) as e:
                print(f"Warning: Detector {name} update failed: {e}")
                results[name] = False
        return results

    def update_batch(
        self,
        scores: list[float],
        predictions: list[int] | None = None,
        true_labels: list[int] | None = None,
    ) -> dict[str, list[bool]]:
        """
        Update detectors with batch of scores/predictions.

        Args:
            scores: List of prediction scores
            predictions: Optional list of binary predictions
            true_labels: Optional list of true labels

        Returns:
            Dict of detector_name -> list of drift_detected per sample
        """
        all_results = {name: [] for name in self.detectors}

        for i, score in enumerate(scores):
            score_results = self.update_score(score)
            for name, detected in score_results.items():
                all_results[name].append(detected)

            if predictions is not None and true_labels is not None:
                pred = predictions[i]
                true_label = true_labels[i]
                pred_results = self.update_prediction(pred, true_label)
                for name, detected in pred_results.items():
                    if detected:
                        all_results[name][-1] = True

        return all_results

    def check_drift(self) -> dict[str, bool]:
        """
        Check current drift status for all detectors.

        Returns:
            Dict of detector_name -> drift_detected
        """
        return {name: detector.drift_detected for name, detector in self.detectors.items()}

    def get_drift_details(self) -> dict[str, dict]:
        """
        Get detailed drift information for all detectors.

        Returns:
            Dict of detector_name -> details dict
        """
        details = {}
        for name, detector in self.detectors.items():
            info = {'drift_detected': detector.drift_detected}
            # Add detector-specific info
            if hasattr(detector, 'width'):
                info['window_width'] = detector.width
            if hasattr(detector, 'estimation'):
                info['estimation'] = detector.estimation
            if hasattr(detector, 'p_value'):
                info['p_value'] = detector.p_value
            details[name] = info
        return details

    def reset(self) -> None:
        """Reset all detectors."""
        self._initialize_detectors()
        self.drift_history = {name: [] for name in self.detectors}

    def get_history(self) -> dict[str, list[dict]]:
        """Get drift history for all detectors."""
        return self.drift_history.copy()

    def save_state(self, path: Path) -> None:
        """Save detector states to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'detector_names': self.detector_names,
            'score_threshold': self.score_threshold,
            'drift_history': self.drift_history,
            'detector_states': {},
        }
        for name, detector in self.detectors.items():
            # Save detector-specific attributes
            state['detector_states'][name] = {}
            for attr in dir(detector):
                if not attr.startswith('_'):
                    try:
                        val = getattr(detector, attr)
                        if not callable(val):
                            state['detector_states'][name][attr] = val
                    except (AttributeError, TypeError):
                        pass
        with open(path, 'w') as f:
            json.dump(state, f, indent=2, default=str)

    @classmethod
    def load_state(cls, path: Path) -> 'RiverDriftDetector':
        """Load detector states from disk."""
        with open(path) as f:
            state = json.load(f)
        detector = cls(
            detectors=state['detector_names'],
            score_threshold=state['score_threshold'],
        )
        detector.drift_history = state['drift_history']
        # Note: Full state restoration would require re-initializing detectors
        # with saved parameters - simplified here
        return detector


class StreamingDriftMonitor:
    """
    High-level streaming drift monitor combining River detectors with PSI/KS.

    Usage:
        monitor = StreamingDriftMonitor(psi_threshold=0.2, ks_threshold=0.05)
        monitor.update(score=0.8, prediction=1, true_label=1)
        alerts = monitor.check_all()
    """

    def __init__(
        self,
        river_detectors: list[str] | None = None,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.05,
        score_threshold: float = 0.5,
        reference_window_size: int = 1000,
        max_feature_history: int | None = 10000,
    ):
        """
        Initialize streaming drift monitor.

        Args:
            river_detectors: List of River detector names
            psi_threshold: PSI threshold for feature drift
            ks_threshold: KS threshold for score drift
            score_threshold: Binary classification threshold
            reference_window_size: Size of reference window for PSI/KS
            max_feature_history: Maximum feature history per feature (None = unlimited)
        """
        self.river_detector = RiverDriftDetector(
            detectors=river_detectors,
            score_threshold=score_threshold,
        )
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.score_threshold = score_threshold
        self.reference_window_size = reference_window_size
        self.max_feature_history = max_feature_history

        # Reference data for PSI/KS
        self.reference_scores: list[float] = []
        self.current_scores: list[float] = []
        self.reference_features: dict[str, list[float]] = {}
        self.current_features: dict[str, list[float]] = {}

        self.alerts_log: list[dict] = []

    def fit_reference(self, scores: list[float], features: dict[str, list[float]] | None = None) -> None:
        """Set reference distribution from training data."""
        self.reference_scores = scores[-self.reference_window_size:]
        if features:
            self.reference_features = {
                k: v[-self.reference_window_size:] for k, v in features.items()
            }

    def update(
        self,
        score: float,
        prediction: int | None = None,
        true_label: int | None = None,
        features: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        Update monitor with new observation.

        Args:
            score: Prediction score (0-1)
            prediction: Binary prediction (0/1)
            true_label: True label (0/1)
            features: Dict of feature_name -> value

        Returns:
            Dict with drift alerts
        """
        alerts = {}

        # Update River detectors
        river_results = self.river_detector.update_score(score)
        if prediction is not None and true_label is not None:
            pred_results = self.river_detector.update_prediction(prediction, true_label)
            river_results.update(pred_results)

        for name, detected in river_results.items():
            if detected:
                alerts[f'river_{name}'] = {
                    'type': 'concept_drift',
                    'detector': name,
                    'score': score,
                    'threshold': 'N/A',
                }

        # Update current window for PSI/KS
        self.current_scores.append(score)
        if features:
            for k, v in features.items():
                if k not in self.current_features:
                    self.current_features[k] = []
                self.current_features[k].append(v)
                # Trim feature history to max_feature_history
                if self.max_feature_history is not None:
                    if len(self.current_features[k]) > self.max_feature_history:
                        self.current_features[k] = self.current_features[k][-self.max_feature_history:]

        # Check PSI/KS periodically (e.g., every 100 samples)
        if len(self.current_scores) % 100 == 0 and len(self.current_scores) >= 50:
            psi_ks_alerts = self._check_psi_ks()
            alerts.update(psi_ks_alerts)

        # Log alerts
        for alert_type, alert_info in alerts.items():
            alert_info['timestamp'] = len(self.current_scores)
            alert_info['alert_type'] = alert_type
            self.alerts_log.append(alert_info)

        return alerts

    def _check_psi_ks(self) -> dict[str, dict]:
        """Check PSI/KS drift on accumulated current window."""
        alerts = {}

        if len(self.reference_scores) == 0 or len(self.current_scores) < 50:
            return alerts

        try:
            import numpy as np

            from src.drift_detection import (
                kolmogorov_smirnov_test,
                population_stability_index,
            )

            # Score drift
            ref_scores = np.array(self.reference_scores)
            cur_scores = np.array(self.current_scores[-self.reference_window_size:])

            psi_val, _ = population_stability_index(ref_scores, cur_scores)
            ks_stat, _ks_p, _ = kolmogorov_smirnov_test(ref_scores, cur_scores)

            if psi_val > self.psi_threshold:
                alerts['psi_score_drift'] = {
                    'type': 'score_drift_psi',
                    'value': psi_val,
                    'threshold': self.psi_threshold,
                }

            if ks_stat > self.ks_threshold:
                alerts['ks_score_drift'] = {
                    'type': 'score_drift_ks',
                    'value': ks_stat,
                    'threshold': self.ks_threshold,
                }

            # Feature drift (sample a few features)
            for feat_name in list(self.reference_features.keys())[:10]:
                if feat_name in self.current_features:
                    ref_feat = np.array(self.reference_features[feat_name])
                    cur_feat = np.array(self.current_features[feat_name][-self.reference_window_size:])
                    if len(ref_feat) > 10 and len(cur_feat) > 10:
                        psi_val, _ = population_stability_index(ref_feat, cur_feat)
                        if psi_val > self.psi_threshold:
                            alerts[f'psi_feature_{feat_name}'] = {
                                'type': 'feature_drift_psi',
                                'column': feat_name,
                                'value': psi_val,
                                'threshold': self.psi_threshold,
                            }

        except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as e:
            print(f"PSI/KS check failed: {e}")

        return alerts

    def check_all(self) -> dict[str, Any]:
        """Check all drift detectors and return comprehensive results."""
        river_drift = self.river_detector.check_drift()
        river_details = self.river_detector.get_drift_details()

        return {
            'river_detectors': river_drift,
            'river_details': river_details,
            'recent_alerts': self.alerts_log[-10:] if self.alerts_log else [],
            'window_sizes': {
                'reference_scores': len(self.reference_scores),
                'current_scores': len(self.current_scores),
            },
        }

    def get_alerts_df(self) -> pd.DataFrame:
        """Get alerts log as DataFrame."""
        if not self.alerts_log:
            return pd.DataFrame()
        return pd.DataFrame(self.alerts_log)

    def save_alerts(self, path: Path) -> None:
        """Save alerts log to CSV."""
        df = self.get_alerts_df()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    def reset_current_window(self) -> None:
        """Reset current monitoring window (call after retraining)."""
        self.current_scores = []
        self.current_features = {}
        self.river_detector.reset()


def create_streaming_monitor(
    psi_threshold: float = 0.2,
    ks_threshold: float = 0.05,
    river_detectors: list[str] | None = None,
) -> StreamingDriftMonitor:
    """Factory function to create configured streaming monitor."""
    return StreamingDriftMonitor(
        river_detectors=river_detectors or ['adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin'],
        psi_threshold=psi_threshold,
        ks_threshold=ks_threshold,
    )


if __name__ == '__main__':
    if not RIVER_AVAILABLE:
        print("River not installed. Run: pip install river")
    else:
        print("River drift detectors available:")
        print("  ADWIN, DDM, EDDM, HDDM_A, HDDM_W, KSWIN")
        print("\nUsage:")
        print("  from drift_river import RiverDriftDetector, StreamingDriftMonitor")