"""Unit tests for drift_river module — River-based concept drift detectors."""

import numpy as np
import pytest
from pathlib import Path

try:
    from src.drift_river import RiverDriftDetector, StreamingDriftMonitor, RIVER_AVAILABLE
except ImportError:
    RIVER_AVAILABLE = False


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestRiverDriftDetector:
    """Tests for RiverDriftDetector class."""

    def test_initialization_all_detectors(self):
        """Test initialization with all detectors."""
        detector = RiverDriftDetector()
        expected = {'adwin', 'ddm', 'eddm', 'hddm_a', 'hddm_w', 'kswin'}
        assert set(detector.detectors.keys()) == expected

    def test_initialization_subset_detectors(self):
        """Test initialization with subset of detectors."""
        detector = RiverDriftDetector(detectors=['adwin', 'ddm', 'kswin'])
        expected = {'adwin', 'ddm', 'kswin'}
        assert set(detector.detectors.keys()) == expected

    def test_update_score_no_drift(self):
        """Test update_score with stable distribution."""
        detector = RiverDriftDetector(detectors=['adwin', 'kswin'])
        np.random.seed(42)

        # Stable scores around 0.1
        for _ in range(100):
            score = np.random.beta(1, 9)
            results = detector.update_score(score)
            # Should not detect drift in stable period
            assert not any(results.values())

    def test_update_score_detects_drift(self):
        """Test update_score detects distribution shift."""
        detector = RiverDriftDetector(detectors=['adwin', 'kswin'])
        np.random.seed(42)

        # Pre-drift: low scores
        for _ in range(100):
            detector.update_score(np.random.beta(1, 9))

        # Drift: high scores
        drift_detected = False
        for _ in range(50):
            results = detector.update_score(np.random.beta(7, 3))
            if any(results.values()):
                drift_detected = True

        assert drift_detected, "Should detect drift when distribution shifts"

    def test_update_prediction_error_based(self):
        """Test update_prediction with error-based detectors."""
        detector = RiverDriftDetector(detectors=['ddm', 'eddm', 'hddm_a', 'hddm_w'])
        np.random.seed(42)

        # Low error rate
        for _ in range(500):
            pred = np.random.binomial(1, 0.05)
            true = np.random.binomial(1, 0.05)
            detector.update_prediction(pred, true)

        # Check no drift detected yet
        assert not any(detector.check_drift().values())

    def test_check_drift_returns_dict(self):
        """Test check_drift returns detector_name -> bool dict."""
        detector = RiverDriftDetector(detectors=['adwin', 'ddm'])
        result = detector.check_drift()

        assert isinstance(result, dict)
        assert set(result.keys()) == {'adwin', 'ddm'}
        assert all(isinstance(v, bool) for v in result.values())

    def test_get_drift_details(self):
        """Test get_drift_details returns detailed info."""
        detector = RiverDriftDetector(detectors=['adwin', 'ddm'])
        details = detector.get_drift_details()

        assert 'adwin' in details
        assert 'ddm' in details
        assert 'drift_detected' in details['adwin']

    def test_reset_clears_state(self):
        """Test reset reinitializes all detectors."""
        detector = RiverDriftDetector(detectors=['adwin', 'ddm'])
        np.random.seed(42)

        # Add some data
        for _ in range(100):
            detector.update_score(np.random.beta(1, 9))

        # Reset
        detector.reset()

        # All should be clean
        assert not any(detector.check_drift().values())
        assert all(len(h) == 0 for h in detector.get_history().values())

    def test_get_history(self):
        """Test get_history returns recorded drift events."""
        detector = RiverDriftDetector(detectors=['adwin', 'kswin'])
        np.random.seed(42)

        # Stable then drift
        for _ in range(50):
            detector.update_score(np.random.beta(1, 9))
        for _ in range(30):
            detector.update_score(np.random.beta(7, 3))

        history = detector.get_history()
        assert 'adwin' in history
        assert 'kswin' in history

    def test_save_load_state(self, tmp_path):
        """Test save_state and load_state."""
        detector = RiverDriftDetector(detectors=['adwin', 'ddm', 'kswin'])
        np.random.seed(42)

        for _ in range(50):
            detector.update_score(np.random.beta(1, 9))

        save_path = tmp_path / "detector_state.json"
        detector.save_state(save_path)
        assert save_path.exists()

        loaded = RiverDriftDetector.load_state(save_path)
        assert set(loaded.detectors.keys()) == set(detector.detectors.keys())
        assert loaded.detector_names == detector.detector_names


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestStreamingDriftMonitor:
    """Tests for StreamingDriftMonitor class."""

    def test_initialization(self):
        """Test StreamingDriftMonitor initialization."""
        monitor = StreamingDriftMonitor(
            river_detectors=['adwin', 'kswin'],
            psi_threshold=0.2,
            ks_threshold=0.05,
        )

        assert monitor.psi_threshold == 0.2
        assert monitor.ks_threshold == 0.05
        assert 'adwin' in monitor.river_detector.detectors
        assert 'kswin' in monitor.river_detector.detectors

    def test_fit_reference(self):
        """Test fit_reference sets reference distributions."""
        monitor = StreamingDriftMonitor()
        np.random.seed(42)

        ref_scores = np.random.beta(1, 9, 1000).tolist()
        ref_features = {
            'feat1': np.random.normal(0, 1, 1000).tolist(),
            'feat2': np.random.normal(5, 2, 1000).tolist(),
        }

        monitor.fit_reference(ref_scores, ref_features)

        assert len(monitor.reference_scores) == 1000
        assert 'feat1' in monitor.reference_features
        assert 'feat2' in monitor.reference_features

    def test_update_without_reference(self):
        """Test update works without reference (river detectors only)."""
        monitor = StreamingDriftMonitor(river_detectors=['adwin', 'kswin'])
        np.random.seed(42)

        # Update without fitting reference
        for _ in range(50):
            alerts = monitor.update(score=np.random.beta(1, 9), prediction=0, true_label=0)
            # River detectors may or may not trigger

        # Should not crash
        result = monitor.check_all()
        assert 'river_detectors' in result
        assert 'window_sizes' in result

    def test_update_with_reference(self):
        """Test update with reference triggers PSI/KS checks."""
        monitor = StreamingDriftMonitor(psi_threshold=0.2, ks_threshold=0.05)
        np.random.seed(42)

        # Fit reference
        ref_scores = np.random.beta(1, 9, 1000).tolist()
        monitor.fit_reference(ref_scores)

        # Normal updates
        for _ in range(50):
            alerts = monitor.update(score=np.random.beta(1, 9), prediction=0, true_label=0)
            assert isinstance(alerts, dict)

        # Drifted updates
        drift_alerts = 0
        for _ in range(50):
            alerts = monitor.update(score=np.random.beta(7, 3), prediction=1, true_label=0)
            if alerts:
                drift_alerts += 1

        # Should detect some drift via PSI/KS
        assert drift_alerts > 0 or len(monitor.alerts_log) > 0

    def test_check_all(self):
        """Test check_all returns comprehensive results."""
        monitor = StreamingDriftMonitor(river_detectors=['adwin', 'kswin'])
        np.random.seed(42)

        for _ in range(100):
            monitor.update(score=np.random.beta(1, 9), prediction=0, true_label=0)

        result = monitor.check_all()

        assert 'river_detectors' in result
        assert 'river_details' in result
        assert 'recent_alerts' in result
        assert 'window_sizes' in result

    def test_reset_current_window(self):
        """Test reset_current_window clears monitoring window."""
        monitor = StreamingDriftMonitor(river_detectors=['adwin', 'kswin'])
        np.random.seed(42)

        for _ in range(100):
            monitor.update(score=np.random.beta(1, 9), prediction=0, true_label=0)

        assert len(monitor.current_scores) == 100

        monitor.reset_current_window()

        assert len(monitor.current_scores) == 0
        assert len(monitor.current_features) == 0
        assert not any(monitor.river_detector.check_drift().values())

    def test_factory_function(self):
        """Test create_streaming_monitor factory."""
        from src.drift_river import create_streaming_monitor

        monitor = create_streaming_monitor(
            psi_threshold=0.15,
            ks_threshold=0.01,
            river_detectors=['adwin', 'ddm'],
        )

        assert monitor.psi_threshold == 0.15
        assert monitor.ks_threshold == 0.01
        assert set(monitor.river_detector.detectors.keys()) == {'adwin', 'ddm'}


@pytest.mark.skipif(not RIVER_AVAILABLE, reason="River library not installed")
class TestIntegration:
    """Integration tests combining River and traditional detectors."""

    def test_river_with_psi_ks(self):
        """Test combined River + PSI/KS detection."""
        monitor = StreamingDriftMonitor(
            river_detectors=['adwin', 'kswin'],
            psi_threshold=0.2,
            ks_threshold=0.05,
        )
        np.random.seed(42)

        # Reference from distribution A
        ref_scores = np.random.beta(1, 9, 1000).tolist()
        monitor.fit_reference(ref_scores)

        # Stream from distribution A (no drift)
        for _ in range(100):
            monitor.update(score=np.random.beta(1, 9), prediction=0, true_label=0)

        result = monitor.check_all()
        # River may have false positives, but PSI/KS should be clean
        assert 'river_detectors' in result

        # Stream from distribution B (drift)
        for _ in range(100):
            monitor.update(score=np.random.beta(7, 3), prediction=1, true_label=0)

        result = monitor.check_all()
        # Should have detected drift via PSI/KS
        assert len(monitor.alerts_log) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])