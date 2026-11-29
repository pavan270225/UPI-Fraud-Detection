"""
Prefect Flow for UPI Fraud Detection Model Retraining Pipeline.

This flow orchestrates the drift detection and retraining workflow using Prefect's
@flow and @task decorators for a more Pythonic, functional approach.

Usage:
    python -m prefect.flow           # Run locally
    prefect deploy prefect/flow.py:upi_fraud_retraining  # Deploy to Prefect Cloud/Server
"""

from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from pathlib import Path
import json
import shutil

from prefect import flow, task, get_run_logger
from prefect.tasks import task_input_hash
from prefect.artifacts import create_markdown_artifact
from prefect.blocks.notifications import SlackWebhook
from prefect.blocks.system import Secret

# Configuration parameters (can be overridden via Prefect parameters or environment)
DEFAULT_PARAMS = {
    "dataset": "ieee-cis",
    "model_name": "lightgbm",
    "psi_threshold": 0.2,
    "ks_threshold": 0.05,
    "reference_window_days": 7,
    "current_window_days": 7,
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "force_retrain": False,
    "production_model_path": "models/ieee-cis_lightgbm.joblib",
    "retrained_model_path": "models/ieee-cis_lightgbm_retrained.joblib",
    "notification_webhook": None,  # Slack webhook URL
}


# ============================================================
# TASKS
# ============================================================

@task(
    name="check_drift",
    description="Run PSI/KS drift detection between reference and current windows",
    retries=2,
    retry_delay_seconds=300,  # 5 minutes
    cache_key_fn=task_input_hash,
    cache_expiration=timedelta(hours=1),
)
def check_drift(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run PSI/KS drift detection on the dataset.

    Returns drift results including alerts.
    """
    logger = get_run_logger()

    # Import pipeline (adjust path as needed for deployment)
    import sys
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root / "src"))

    from pipeline import stage_drift

    logger.info(f"Running drift detection on dataset: {params['dataset']}")

    result = stage_drift(
        dataset=params["dataset"],
        reference_window_days=params["reference_window_days"],
        current_window_days=params["current_window_days"],
    )

    alerts = result.get("alerts", [])
    logger.info(f"Drift detection complete. Alerts: {len(alerts)}")

    # Create artifact for drift results
    create_markdown_artifact(
        key="drift-report",
        markdown=format_drift_report(result),
        description="Drift Detection Report",
    )

    return result


@task(
    name="decide_retrain",
    description="Decide whether to retrain based on drift alerts",
)
def decide_retrain(drift_result: Dict[str, Any], params: Dict[str, Any]) -> bool:
    """
    Branch decision: return True if retraining should proceed.

    Returns True if drift detected or force_retrain is enabled.
    """
    logger = get_run_logger()

    alerts = drift_result.get("alerts", []) if drift_result else []
    force_retrain = params.get("force_retrain", False)

    should_retrain = force_retrain or len(alerts) > 0

    if should_retrain:
        logger.info(f"Retraining triggered: force={force_retrain}, alerts={len(alerts)}")
    else:
        logger.info("No drift detected. Skipping retraining.")

    return should_retrain


@task(
    name="retrain_model",
    description="Retrain the model with drift-triggered configuration",
    retries=2,
    retry_delay_seconds=300,
)
def retrain_model(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute drift-triggered retraining.

    Uses the pipeline's stage_retrain function.
    """
    logger = get_run_logger()

    import sys
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root / "src"))

    from pipeline import stage_retrain

    logger.info(f"Starting retraining for {params['model_name']} on {params['dataset']}")

    result = stage_retrain(
        dataset=params["dataset"],
        model_name=params["model_name"],
        train_ratio=params["train_ratio"],
        val_ratio=params["val_ratio"],
        test_ratio=params["test_ratio"],
        psi_threshold=params["psi_threshold"],
        ks_threshold=params["ks_threshold"],
        force=params.get("force_retrain", False),
    )

    logger.info(
        f"Retraining complete. Retrained: {result['retrained']}, "
        f"Trigger: {result['trigger']}, "
        f"Val PR-AUC: {result['val_metrics']['pr_auc']:.4f}, "
        f"Test PR-AUC: {result['test_metrics']['pr_auc']:.4f}"
    )

    # Create artifact for retraining results
    create_markdown_artifact(
        key="retraining-report",
        markdown=format_retraining_report(result),
        description="Retraining Report",
    )

    return result


@task(
    name="evaluate_model",
    description="Evaluate the retrained model on test split",
    retries=2,
    retry_delay_seconds=300,
)
def evaluate_model(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate the retrained model.

    Uses the pipeline's stage_evaluate function.
    """
    logger = get_run_logger()

    import sys
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root / "src"))

    from pipeline import stage_evaluate

    retrained_path = params["retrained_model_path"]

    logger.info(f"Evaluating model at: {retrained_path}")

    result = stage_evaluate(
        dataset=params["dataset"],
        model_name=params["model_name"],
        model_path=retrained_path,
    )

    test_metrics = result.get("test_metrics", {})
    logger.info(
        f"Evaluation complete. "
        f"Test PR-AUC: {test_metrics.get('pr_auc', 'N/A'):.4f}, "
        f"Test ROC-AUC: {test_metrics.get('roc_auc', 'N/A'):.4f}"
    )

    # Create artifact for evaluation results
    create_markdown_artifact(
        key="evaluation-report",
        markdown=format_evaluation_report(result),
        description="Model Evaluation Report",
    )

    return result


@task(
    name="promote_model",
    description="Promote retrained model to production path",
)
def promote_model(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Copy retrained model to production location.
    """
    logger = get_run_logger()

    retrained_path = Path(params["retrained_model_path"])
    production_path = Path(params["production_model_path"])

    if not retrained_path.exists():
        raise FileNotFoundError(f"Retrained model not found: {retrained_path}")

    # Ensure parent directory exists
    production_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy model file
    shutil.copy2(retrained_path, production_path)

    # Copy metadata if exists
    retrained_meta = retrained_path.with_suffix(".json")
    production_meta = production_path.with_suffix(".json")
    if retrained_meta.exists():
        shutil.copy2(retrained_meta, production_meta)

    result = {
        "promoted": True,
        "from": str(retrained_path),
        "to": str(production_path),
        "timestamp": datetime.now().isoformat(),
    }

    logger.info(f"Model promoted: {retrained_path} -> {production_path}")

    return result


@task(
    name="notify",
    description="Send notification with pipeline results",
    retries=1,
    retry_delay_seconds=60,
)
def notify(
    params: Dict[str, Any],
    drift_result: Dict[str, Any],
    retrain_result: Optional[Dict[str, Any]] = None,
    eval_result: Optional[Dict[str, Any]] = None,
    promotion_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Send Slack/email notification with aggregated pipeline results.
    """
    logger = get_run_logger()

    message = build_notification_message(
        params=params,
        drift_result=drift_result,
        retrain_result=retrain_result,
        eval_result=eval_result,
        promotion_result=promotion_result,
    )

    # Send to Slack if webhook configured
    webhook_url = params.get("notification_webhook")
    sent = False

    if webhook_url:
        sent = send_slack_notification(webhook_url, message)
        if sent:
            logger.info("Slack notification sent successfully")
        else:
            logger.warning("Failed to send Slack notification")
    else:
        logger.info("No notification webhook configured, skipping Slack")

    # Create markdown artifact for the notification
    create_markdown_artifact(
        key="pipeline-notification",
        markdown=message,
        description="Pipeline Notification",
    )

    return {"notification_sent": sent, "message": message}


@task(
    name="notify_no_retrain",
    description="Send notification when no retraining was needed",
)
def notify_no_retrain(params: Dict[str, Any], drift_result: Dict[str, Any]) -> Dict[str, Any]:
    """Send notification when no drift was detected."""
    logger = get_run_logger()

    alerts = drift_result.get("alerts", []) if drift_result else []

    message = (
        f"# UPI Fraud Detection - Daily Drift Check\n\n"
        f"• **Dataset**: `{params['dataset']}`\n"
        f"• **Model**: `{params['model_name']}`\n"
        f"• **Status**: No drift detected ✅\n"
        f"• **Alerts**: {len(alerts)}\n"
        f"• **Action**: No retraining needed\n"
        f"• **Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    webhook_url = params.get("notification_webhook")
    sent = False

    if webhook_url:
        sent = send_slack_notification(webhook_url, message)

    create_markdown_artifact(
        key="pipeline-notification",
        markdown=message,
        description="Pipeline Notification (No Retrain)",
    )

    logger.info("No-retrain notification sent")

    return {"notification_sent": sent, "message": message}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_drift_report(result: Dict[str, Any]) -> str:
    """Format drift results as markdown."""
    if not result:
        return "No drift results available."

    alerts = result.get("alerts", [])

    md = [
        "# Drift Detection Report\n",
        f"**Dataset**: {result.get('dataset', 'N/A')}",
        f"**Reference Window**: {result.get('reference_window', 'N/A')}",
        f"**Current Window**: {result.get('current_window', 'N/A')}",
        f"**Reference Size**: {result.get('ref_size', 'N/A')}",
        f"**Current Size**: {result.get('cur_size', 'N/A')}",
        f"**Alerts Found**: {len(alerts)}\n",
    ]

    if alerts:
        md.append("## Alerts\n")
        md.append("| Type | Column | Metric | Value | Threshold |")
        md.append("|------|--------|--------|-------|-----------|")
        for alert in alerts:
            md.append(
                f"| {alert.get('type', 'N/A')} | "
                f"{alert.get('column', 'N/A')} | "
                f"{alert.get('metric', 'N/A')} | "
                f"{alert.get('value', 0):.4f} | "
                f"{alert.get('threshold', 'N/A')} |"
            )
    else:
        md.append("No drift alerts detected. ✅")

    return "\n".join(md)


def format_retraining_report(result: Dict[str, Any]) -> str:
    """Format retraining results as markdown."""
    if not result:
        return "No retraining results available."

    md = [
        "# Retraining Report\n",
        f"**Dataset**: {result.get('dataset', 'N/A')}",
        f"**Model**: {result.get('model', 'N/A')}",
        f"**Retrained**: {result.get('retrained', False)}",
        f"**Trigger**: {result.get('trigger', 'N/A')}\n",
        "## Validation Metrics\n",
    ]

    val_metrics = result.get("val_metrics", {})
    for key, value in val_metrics.items():
        if isinstance(value, float):
            md.append(f"- **{key}**: {value:.4f}")
        else:
            md.append(f"- **{key}**: {value}")

    md.append("\n## Test Metrics\n")
    test_metrics = result.get("test_metrics", {})
    for key, value in test_metrics.items():
        if isinstance(value, float):
            md.append(f"- **{key}**: {value:.4f}")
        else:
            md.append(f"- **{key}**: {value}")

    return "\n".join(md)


def format_evaluation_report(result: Dict[str, Any]) -> str:
    """Format evaluation results as markdown."""
    if not result:
        return "No evaluation results available."

    md = [
        "# Model Evaluation Report\n",
        f"**Dataset**: {result.get('dataset', 'N/A')}",
        f"**Model**: {result.get('model', 'N/A')}\n",
        "## Test Metrics\n",
    ]

    test_metrics = result.get("test_metrics", {})
    for key, value in test_metrics.items():
        if isinstance(value, float):
            md.append(f"- **{key}**: {value:.4f}")
        else:
            md.append(f"- **{key}**: {value}")

    md.append(f"\n- **Optimal Threshold**: {result.get('optimal_threshold', 'N/A'):.4f}")
    md.append(f"- **Threshold Metrics**: {json.dumps(result.get('threshold_metrics', {}), indent=2)}")

    return "\n".join(md)


def build_notification_message(
    params: Dict[str, Any],
    drift_result: Dict[str, Any],
    retrain_result: Optional[Dict[str, Any]] = None,
    eval_result: Optional[Dict[str, Any]] = None,
    promotion_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a formatted notification message for Slack/Markdown."""

    lines = [
        "# UPI Fraud Detection - Retraining Pipeline\n",
        f"**Dataset**: `{params['dataset']}`",
        f"**Model**: `{params['model_name']}`",
        f"**Trigger**: {'Force' if params.get('force_retrain') else 'Drift Detected'}",
        f"**Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "## Drift Detection\n",
    ]

    if drift_result:
        alerts = drift_result.get("alerts", [])
        lines.append(f"**Alerts**: {len(alerts)}")
        if alerts:
            lines.append("\n| Type | Column | Metric | Value |")
            lines.append("|------|--------|--------|-------|")
            for alert in alerts[:10]:
                lines.append(
                    f"| {alert.get('type', 'N/A')} | "
                    f"{alert.get('column', 'N/A')} | "
                    f"{alert.get('metric', 'N/A')} | "
                    f"{alert.get('value', 0):.4f} |"
                )
            if len(alerts) > 10:
                lines.append(f"\n*... and {len(alerts) - 10} more alerts*")
    else:
        lines.append("No drift data available.")

    lines.append("\n## Retraining\n")

    if retrain_result:
        lines.append(f"- **Retrained**: {retrain_result.get('retrained', False)}")
        lines.append(f"- **Trigger**: {retrain_result.get('trigger', 'N/A')}")
        val_metrics = retrain_result.get("val_metrics", {})
        test_metrics = retrain_result.get("test_metrics", {})
        lines.append(f"- **Val PR-AUC**: {val_metrics.get('pr_auc', 'N/A'):.4f}")
        lines.append(f"- **Test PR-AUC**: {test_metrics.get('pr_auc', 'N/A'):.4f}")
    else:
        lines.append("No retraining performed.")

    lines.append("\n## Evaluation\n")

    if eval_result:
        test_metrics = eval_result.get("test_metrics", {})
        lines.append(f"- **Test PR-AUC**: {test_metrics.get('pr_auc', 'N/A'):.4f}")
        lines.append(f"- **Test ROC-AUC**: {test_metrics.get('roc_auc', 'N/A'):.4f}")
        lines.append(f"- **Optimal Threshold**: {eval_result.get('optimal_threshold', 'N/A'):.4f}")
    else:
        lines.append("No evaluation performed.")

    lines.append("\n## Promotion\n")

    if promotion_result:
        lines.append(f"- **Promoted**: {promotion_result.get('promoted', False)}")
        lines.append(f"- **To**: `{promotion_result.get('to', 'N/A')}`")
    else:
        lines.append("No promotion performed.")

    return "\n".join(lines)


def send_slack_notification(webhook_url: str, message: str) -> bool:
    """Send notification to Slack via webhook."""
    import requests

    try:
        # Slack expects a JSON payload with 'text' field for simple messages
        # For markdown, we use 'blocks' but webhook only supports 'text'
        # So we send plain text version
        plain_text = message.replace("# ", "").replace("**", "").replace("`", "")

        response = requests.post(
            webhook_url,
            json={"text": plain_text},
            timeout=10,
        )
        response.raise_for_status()
        return True
    except Exception as e:
        print(f"Failed to send Slack notification: {e}")
        return False


# ============================================================
# MAIN FLOW
# ============================================================

@flow(
    name="upi_fraud_retraining",
    description="UPI Fraud Detection drift detection and automated retraining pipeline",
    retries=0,  # Handled at task level
    timeout_seconds=3600,  # 1 hour timeout
)
def upi_fraud_retraining(
    dataset: str = "ieee-cis",
    model_name: str = "lightgbm",
    psi_threshold: float = 0.2,
    ks_threshold: float = 0.05,
    reference_window_days: int = 7,
    current_window_days: int = 7,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    force_retrain: bool = False,
    production_model_path: str = "models/ieee-cis_lightgbm.joblib",
    retrained_model_path: str = "models/ieee-cis_lightgbm_retrained.joblib",
    notification_webhook: Optional[str] = None,
):
    """
    Main Prefect flow for UPI Fraud Detection retraining pipeline.

    This flow:
    1. Checks for data drift using PSI/KS tests
    2. Decides whether to retrain based on drift alerts
    3. Retrains the model if needed
    4. Evaluates the retrained model
    5. Promotes the model to production
    6. Sends notifications with results

    Parameters can be overridden at runtime via Prefect UI or CLI.
    """
    logger = get_run_logger()

    # Collect all parameters
    params = {
        "dataset": dataset,
        "model_name": model_name,
        "psi_threshold": psi_threshold,
        "ks_threshold": ks_threshold,
        "reference_window_days": reference_window_days,
        "current_window_days": current_window_days,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "force_retrain": force_retrain,
        "production_model_path": production_model_path,
        "retrained_model_path": retrained_model_path,
        "notification_webhook": notification_webhook,
    }

    logger.info(f"Starting UPI Fraud Retraining Pipeline")
    logger.info(f"Parameters: {json.dumps(params, default=str)}")

    # Task 1: Check drift
    drift_result = check_drift(params)

    # Task 2: Decide whether to retrain
    should_retrain = decide_retrain(drift_result, params)

    # Conditional execution based on drift decision
    if should_retrain:
        # Task 3: Retrain model
        retrain_result = retrain_model(params)

        # Task 4: Evaluate model
        eval_result = evaluate_model(params)

        # Task 5: Promote model
        promotion_result = promote_model(params)

        # Task 6: Notify with full results
        notify(params, drift_result, retrain_result, eval_result, promotion_result)
    else:
        # Notify no retrain needed
        notify_no_retrain(params, drift_result)

    logger.info("Pipeline completed successfully")


# ============================================================
# DEPLOYMENT HELPERS
# ============================================================

def create_deployment():
    """Create a Prefect deployment for this flow."""
    from prefect.deployments import Deployment
    from prefect.server.schemas.schedules import CronSchedule

    deployment = Deployment.build_from_flow(
        flow=upi_fraud_retraining,
        name="upi-fraud-daily-retraining",
        schedule=CronSchedule(cron="0 0 * * *"),  # Daily at midnight
        tags=["ml", "fraud-detection", "retraining"],
        parameters=DEFAULT_PARAMS,
        work_queue_name="ml-retraining",
    )

    deployment.apply()
    return deployment


def run_local():
    """Run the flow locally for testing."""
    upi_fraud_retraining()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "deploy":
        create_deployment()
        print("Deployment created successfully")
    else:
        run_local()