"""UPI Fraud Detection source package."""

from .drift_river import (
    RiverDriftDetector,
    StreamingDriftMonitor,
    create_streaming_monitor,
    RIVER_AVAILABLE,
)
from .drift_detection import (
    DriftMonitor,
    population_stability_index,
    kolmogorov_smirnov_test,
    psi_on_dataframe,
    detect_drift_rolling,
    should_retrain_from_drift,
    generate_drift_report,
    alert_key,
)
from .models import (
    MODEL_CONFIGS,
    ModelTrainingError,
    evaluate_model,
    get_model,
    save_model,
    train_model,
    train_all_baselines,
    load_model,
    rolling_time_cv,
    tune_hyperparameters,
)

__all__ = [
    "RiverDriftDetector",
    "StreamingDriftMonitor",
    "create_streaming_monitor",
    "RIVER_AVAILABLE",
    "DriftMonitor",
    "population_stability_index",
    "kolmogorov_smirnov_test",
    "psi_on_dataframe",
    "detect_drift_rolling",
    "should_retrain_from_drift",
    "generate_drift_report",
    "alert_key",
    "MODEL_CONFIGS",
    "ModelTrainingError",
    "evaluate_model",
    "get_model",
    "save_model",
    "train_model",
    "train_all_baselines",
    "load_model",
    "rolling_time_cv",
    "tune_hyperparameters",
]

