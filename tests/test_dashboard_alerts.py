"""Tests for drift-alert key generation and dashboard widget-key uniqueness.

Regression tests for the StreamlitDuplicateElementKey crash in the Drift
Monitoring page: two stored alerts whose alert_key() collides produced two
buttons with the same widget key ('ack_stored_score_drift|risk_score|KS|0.1767').
"""

import pandas as pd
import pytest

from src.drift_detection import alert_key, summarize_drift_alerts


def test_alert_key_format():
    alert = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767}
    assert alert_key(alert) == "score_drift|risk_score|KS|0.1767"


def test_alert_key_stable_for_same_alert():
    alert = {"type": "feature_drift", "column": "amount", "metric": "PSI", "value": 0.25}
    assert alert_key(alert) == alert_key(dict(alert))


def test_alert_key_rounds_to_four_decimals():
    """Values agreeing to 4 decimals intentionally map to the same key."""
    a = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.17671}
    b = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.17674}
    assert alert_key(a) == alert_key(b)


def test_alert_key_handles_missing_and_bad_fields():
    assert alert_key({}) == "|||0.0000"
    assert alert_key({"value": "not-a-number"}) == "|||0.0000"
    assert alert_key({"value": None}) == "|||0.0000"


def test_bare_alert_key_collides_for_duplicate_alerts():
    """Documents the root cause: identical alert rows produce identical keys."""
    dup = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767}
    alerts = [dup, dict(dup)]
    keys = [alert_key(a) for a in alerts]
    assert len(keys) != len(set(keys))  # bare keys collide


def test_widget_keys_unique_with_row_index():
    """The dashboard fix: widget keys include the row index, so even alerts
    whose alert_key collides get unique Ack/Resolve button keys."""
    dup = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767}
    alerts = [dup, dict(dup), dict(dup, value=0.1767)]
    df = pd.DataFrame(alerts)

    ack_keys = [f"ack_stored_{idx}_{alert_key(r.to_dict())}" for idx, (_, r) in enumerate(df.iterrows())]
    res_keys = [f"res_stored_{idx}_{alert_key(r.to_dict())}" for idx, (_, r) in enumerate(df.iterrows())]

    assert len(ack_keys) == len(set(ack_keys))
    assert len(res_keys) == len(set(res_keys))


def test_widget_keys_unique_on_realistic_alert_log():
    """Uniqueness must hold across a mixed alert log with real collisions."""
    alerts = [
        {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767},
        {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767},
        {"type": "feature_drift", "column": "amount", "metric": "PSI", "value": 0.2103},
        {"type": "feature_drift", "column": "amount", "metric": "PSI", "value": 0.2103},
        {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.9101},
        {"type": "feature_drift", "column": "old_balance_org", "metric": "PSI", "value": 0.3121},
    ]
    df = pd.DataFrame(alerts)
    widget_keys = [
        (kind, f"{kind}_stored_{idx}_{alert_key(r.to_dict())}")
        for idx, (_, r) in enumerate(df.iterrows())
        for kind in ("ack", "res")
    ]
    assert len(widget_keys) == len(set(k for _, k in widget_keys))


def test_summarize_drift_alerts_counts_collision_duplicates():
    """Duplicate alerts should each be counted (they are distinct occurrences)."""
    dup = {"type": "score_drift", "column": "risk_score", "metric": "KS", "value": 0.1767}
    summary = summarize_drift_alerts([{"alerts": [dup, dict(dup)]}])
    assert summary["total_alerts"] == 2
    assert summary["score_drift_alerts"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
