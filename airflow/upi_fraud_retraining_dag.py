"""
Airflow DAG for UPI Fraud Detection Model Retraining Pipeline.

This DAG orchestrates the drift detection and retraining workflow:
1. check_drift - Runs PSI/KS drift detection on the latest data
2. decide_retrain - Branches based on drift alerts
3. retrain_model - Retrains the model if drift detected
4. evaluate_model - Evaluates the retrained model
5. promote_model - Promotes the retrained model to production
6. notify - Sends notification with metrics

Schedule: Daily (can also be triggered via API)
"""

from datetime import datetime, timedelta
from typing import Dict, Any, List
import json

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.trigger_rule import TriggerRule
from airflow.models import Variable

# Default arguments for the DAG
default_args = {
    "owner": "ml-ops",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email": ["ml-ops@example.com"],  # Replace with actual email
}

# DAG configuration parameters (can be overridden via Airflow Variables or UI)
DAG_PARAMS = {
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

# Get parameters from Airflow Variables if set
def get_dag_params() -> Dict[str, Any]:
    """Get DAG parameters from Airflow Variables with defaults."""
    params = DAG_PARAMS.copy()
    for key in params:
        if Variable.get(f"upi_fraud_{key}", default_var=None) is not None:
            val = Variable.get(f"upi_fraud_{key}")
            # Try to parse as JSON for complex types
            try:
                params[key] = json.loads(val)
            except (json.JSONDecodeError, TypeError):
                params[key] = val
    return params


def check_drift(**context) -> Dict[str, Any]:
    """
    Run PSI/KS drift detection between reference and current windows.

    Returns drift results including alerts via XCom.
    """
    import sys
    sys.path.insert(0, "/opt/airflow/dags/src")  # Path to src in container

    from src.pipeline import stage_drift

    params = get_dag_params()

    result = stage_drift(
        dataset=params["dataset"],
        reference_window_days=params["reference_window_days"],
        current_window_days=params["current_window_days"],
    )

    # Push to XCom for downstream tasks
    context["ti"].xcom_push(key="drift_result", value=result)

    return result


def decide_retrain(**context) -> str:
    """
    Branch decision: check if drift alerts exist and decide next task.

    Returns task_id of the next task to execute.
    """
    ti = context["ti"]
    drift_result = ti.xcom_pull(task_ids="check_drift", key="drift_result")

    if drift_result is None:
        # Fallback: try pulling from return value
        drift_result = ti.xcom_pull(task_ids="check_drift")

    alerts = drift_result.get("alerts", []) if drift_result else []
    params = get_dag_params()

    force_retrain = params.get("force_retrain", False)

    if force_retrain or len(alerts) > 0:
        print(f"Drift detected or force_retrain=True. Alerts: {len(alerts)}. Proceeding to retrain.")
        return "retrain_model"
    else:
        print("No drift detected. Skipping retrain, proceeding to notification.")
        return "notify_no_retrain"


def retrain_model(**context) -> Dict[str, Any]:
    """
    Retrain the model with drift-triggered configuration.

    Uses the same parameters as the pipeline's stage_retrain function.
    """
    import sys
    sys.path.insert(0, "/opt/airflow/dags/src")

    from src.pipeline import stage_retrain

    params = get_dag_params()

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

    # Push to XCom for downstream tasks
    context["ti"].xcom_push(key="retrain_result", value=result)

    return result


def evaluate_model(**context) -> Dict[str, Any]:
    """
    Evaluate the retrained model on the test split.
    """
    import sys
    sys.path.insert(0, "/opt/airflow/dags/src")

    from src.pipeline import stage_evaluate

    params = get_dag_params()

    # The retrained model path
    retrained_path = params["retrained_model_path"]

    result = stage_evaluate(
        dataset=params["dataset"],
        model_name=params["model_name"],
        model_path=retrained_path,
    )

    context["ti"].xcom_push(key="evaluation_result", value=result)

    return result


def promote_model(**context) -> Dict[str, Any]:
    """
    Promote the retrained model to production by copying it to the production path.

    This updates the symlink or copies the model file to the production location.
    """
    import shutil
    from pathlib import Path

    params = get_dag_params()

    retrained_path = Path(params["retrained_model_path"])
    production_path = Path(params["production_model_path"])

    if not retrained_path.exists():
        raise FileNotFoundError(f"Retrained model not found: {retrained_path}")

    # Ensure parent directory exists
    production_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy the model file
    shutil.copy2(retrained_path, production_path)

    # Also copy metadata if exists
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

    context["ti"].xcom_push(key="promotion_result", value=result)

    print(f"Model promoted: {retrained_path} -> {production_path}")

    return result


def notify(**context) -> Dict[str, Any]:
    """
    Send notification (Slack/email) with pipeline metrics.

    Aggregates results from all previous tasks and sends a summary.
    """
    ti = context["ti"]

    # Pull results from XCom
    drift_result = ti.xcom_pull(task_ids="check_drift", key="drift_result")
    retrain_result = ti.xcom_pull(task_ids="retrain_model", key="retrain_result")
    eval_result = ti.xcom_pull(task_ids="evaluate_model", key="evaluation_result")
    promotion_result = ti.xcom_pull(task_ids="promote_model", key="promotion_result")

    # Also try pulling from return values if keys not found
    if drift_result is None:
        drift_result = ti.xcom_pull(task_ids="check_drift")
    if retrain_result is None:
        retrain_result = ti.xcom_pull(task_ids="retrain_model")
    if eval_result is None:
        eval_result = ti.xcom_pull(task_ids="evaluate_model")
    if promotion_result is None:
        promotion_result = ti.xcom_pull(task_ids="promote_model")

    params = get_dag_params()

    # Build notification message
    message = build_notification_message(
        params=params,
        drift_result=drift_result,
        retrain_result=retrain_result,
        eval_result=eval_result,
        promotion_result=promotion_result,
    )

    # Send notification (Slack webhook if configured)
    webhook_url = params.get("notification_webhook")
    if webhook_url:
        send_slack_notification(webhook_url, message)

    # Also log for Airflow logs
    print("=" * 60)
    print("NOTIFICATION:")
    print(message)
    print("=" * 60)

    result = {
        "notification_sent": True,
        "webhook_used": webhook_url is not None,
        "message": message,
    }

    context["ti"].xcom_push(key="notification_result", value=result)

    return result


def notify_no_retrain(**context) -> Dict[str, Any]:
    """
    Send notification when no retraining was needed.
    """
    ti = context["ti"]
    drift_result = ti.xcom_pull(task_ids="check_drift", key="drift_result")

    if drift_result is None:
        drift_result = ti.xcom_pull(task_ids="check_drift")

    params = get_dag_params()

    message = (
        f"*UPI Fraud Detection - Daily Drift Check*\n"
        f"• Dataset: `{params['dataset']}`\n"
        f"• Model: `{params['model_name']}`\n"
        f"• Status: No drift detected ✅\n"
        f"• Alerts: {len(drift_result.get('alerts', [])) if drift_result else 0}\n"
        f"• Action: No retraining needed\n"
        f"• Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    webhook_url = params.get("notification_webhook")
    if webhook_url:
        send_slack_notification(webhook_url, message)

    print("=" * 60)
    print("NOTIFICATION (No Retrain):")
    print(message)
    print("=" * 60)

    return {"notification_sent": True, "message": message}


def build_notification_message(
    params: Dict[str, Any],
    drift_result: Dict[str, Any],
    retrain_result: Dict[str, Any],
    eval_result: Dict[str, Any],
    promotion_result: Dict[str, Any],
) -> str:
    """Build a formatted notification message."""

    lines = [
        f"*UPI Fraud Detection - Retraining Pipeline*",
        f"• Dataset: `{params['dataset']}`",
        f"• Model: `{params['model_name']}`",
        f"• Trigger: {'Force' if params.get('force_retrain') else 'Drift Detected'}",
        f"",
        f"*Drift Detection:*",
    ]

    if drift_result:
        alerts = drift_result.get("alerts", [])
        lines.append(f"  • Alerts: {len(alerts)}")
        for alert in alerts[:5]:  # Limit to first 5
            lines.append(f"    - {alert.get('type', 'N/A')}: {alert.get('column', 'N/A')} ({alert.get('metric', 'N/A')}={alert.get('value', 0):.4f})")
        if len(alerts) > 5:
            lines.append(f"    ... and {len(alerts) - 5} more")

    lines.append(f"")
    lines.append(f"*Retraining:*")

    if retrain_result:
        lines.append(f"  • Retrained: {retrain_result.get('retrained', False)}")
        lines.append(f"  • Trigger: {retrain_result.get('trigger', 'N/A')}")
        lines.append(f"  • Val PR-AUC: {retrain_result.get('val_metrics', {}).get('pr_auc', 'N/A'):.4f}")
        lines.append(f"  • Test PR-AUC: {retrain_result.get('test_metrics', {}).get('pr_auc', 'N/A'):.4f}")

    lines.append(f"")
    lines.append(f"*Evaluation:*")

    if eval_result:
        test_metrics = eval_result.get("test_metrics", {})
        lines.append(f"  • Test PR-AUC: {test_metrics.get('pr_auc', 'N/A'):.4f}")
        lines.append(f"  • Test ROC-AUC: {test_metrics.get('roc_auc', 'N/A'):.4f}")
        lines.append(f"  • Optimal Threshold: {eval_result.get('optimal_threshold', 'N/A'):.4f}")

    lines.append(f"")
    lines.append(f"*Promotion:*")

    if promotion_result:
        lines.append(f"  • Promoted: {promotion_result.get('promoted', False)}")
        lines.append(f"  • To: {promotion_result.get('to', 'N/A')}")

    lines.append(f"")
    lines.append(f"• Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return "\n".join(lines)


def send_slack_notification(webhook_url: str, message: str) -> bool:
    """Send notification to Slack via webhook."""
    import requests

    try:
        response = requests.post(
            webhook_url,
            json={"text": message},
            timeout=10,
        )
        response.raise_for_status()
        return True
    except Exception as e:
        print(f"Failed to send Slack notification: {e}")
        return False


# Create the DAG
with DAG(
    dag_id="upi_fraud_retraining",
    default_args=default_args,
    description="UPI Fraud Detection drift detection and automated retraining pipeline",
    schedule_interval="@daily",  # Runs daily at midnight
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "fraud-detection", "retraining", "drift-detection"],
    params=DAG_PARAMS,  # Allow parameter override via UI
) as dag:

    # Task 1: Check for drift
    check_drift_task = PythonOperator(
        task_id="check_drift",
        python_callable=check_drift,
        provide_context=True,
        doc_md="""
        ## Check Drift

        Runs PSI/KS drift detection between reference and current time windows.
        Uses the `stage_drift` function from the pipeline module.

        **Outputs to XCom:**
        - `drift_result`: Full drift detection results including alerts
        """,
    )

    # Task 2: Decide whether to retrain
    decide_retrain_task = BranchPythonOperator(
        task_id="decide_retrain",
        python_callable=decide_retrain,
        provide_context=True,
        doc_md="""
        ## Decide Retrain

        Branches based on drift detection results:
        - If drift alerts exist OR force_retrain=True → `retrain_model`
        - Otherwise → `notify_no_retrain`
        """,
    )

    # Task 3a: Retrain model (if drift detected)
    retrain_model_task = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
        provide_context=True,
        doc_md="""
        ## Retrain Model

        Executes drift-triggered retraining using `stage_retrain` from pipeline.
        Trains on the full training data and saves the retrained model.

        **Outputs to XCom:**
        - `retrain_result`: Retraining results including metrics and drift alerts
        """,
    )

    # Task 4: Evaluate retrained model
    evaluate_model_task = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
        provide_context=True,
        doc_md="""
        ## Evaluate Model

        Evaluates the retrained model on the test split using `stage_evaluate`.

        **Outputs to XCom:**
        - `evaluation_result`: Evaluation metrics including PR-AUC, ROC-AUC, optimal threshold
        """,
    )

    # Task 5: Promote model to production
    promote_model_task = PythonOperator(
        task_id="promote_model",
        python_callable=promote_model,
        provide_context=True,
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
        doc_md="""
        ## Promote Model

        Copies the retrained model to the production path.
        Updates the production model file and metadata.
        """,
    )

    # Task 6a: Notify with full results (after retraining)
    notify_task = PythonOperator(
        task_id="notify",
        python_callable=notify,
        provide_context=True,
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
        doc_md="""
        ## Notify

        Sends Slack/email notification with aggregated pipeline results.
        Includes drift alerts, retraining metrics, evaluation metrics, and promotion status.
        """,
    )

    # Task 6b: Notify no retrain needed (if no drift)
    notify_no_retrain_task = PythonOperator(
        task_id="notify_no_retrain",
        python_callable=notify_no_retrain,
        provide_context=True,
        doc_md="""
        ## Notify (No Retrain)

        Sends notification when no drift was detected and no retraining was performed.
        """,
    )

    # Define task dependencies
    check_drift_task >> decide_retrain_task

    # Branch: drift detected -> retrain -> evaluate -> promote -> notify
    decide_retrain_task >> retrain_model_task >> evaluate_model_task >> promote_model_task >> notify_task

    # Branch: no drift -> notify_no_retrain
    decide_retrain_task >> notify_no_retrain_task


# Export for Airflow
dag.doc_md = """
# UPI Fraud Detection Retraining Pipeline

This DAG automates the drift detection and model retraining workflow for the UPI Fraud Detection system.

## Schedule
- **Default**: Daily at midnight (`@daily`)
- **Manual**: Can be triggered via Airflow UI or API

## Parameters (configurable via Airflow Variables or UI)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `dataset` | `ieee-cis` | Dataset to use (ieee-cis, paysim) |
| `model_name` | `lightgbm` | Model to retrain |
| `psi_threshold` | `0.2` | PSI threshold for drift detection |
| `ks_threshold` | `0.05` | KS threshold for drift detection |
| `reference_window_days` | `7` | Reference window size in days |
| `current_window_days` | `7` | Current window size in days |
| `train_ratio` | `0.7` | Training data ratio |
| `val_ratio` | `0.15` | Validation data ratio |
| `test_ratio` | `0.15` | Test data ratio |
| `force_retrain` | `false` | Force retrain even without drift |
| `production_model_path` | `models/ieee-cis_lightgbm.joblib` | Production model path |
| `retrained_model_path` | `models/ieee-cis_lightgbm_retrained.joblib` | Retrained model path |
| `notification_webhook` | `null` | Slack webhook URL for notifications |

## Task Flow
```
check_drift → decide_retrain → retrain_model → evaluate_model → promote_model → notify
                    ↓
              notify_no_retrain
```

## XCom Data Flow
- `check_drift` → `drift_result` (alerts, windows, sizes)
- `retrain_model` → `retrain_result` (retrained, trigger, metrics)
- `evaluate_model` → `evaluation_result` (test_metrics, threshold)
- `promote_model` → `promotion_result` (promoted, paths)
- `notify` → `notification_result` (sent, message)
"""

if __name__ == "__main__":
    # For local testing
    dag.test()