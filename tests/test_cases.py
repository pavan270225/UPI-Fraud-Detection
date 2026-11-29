#!/usr/bin/env python
"""
Real-life test cases for UPI Fraud Detection System - PREDICTION API

Run: python test_cases.py
Tests the /predict endpoint in src/api.py using Starlette TestClient
"""

from starlette.testclient import TestClient
from src.api import app

client = TestClient(app)

TEST_CASES = [
    {
        "name": "✅ Known Fraud (IEEE-CIS test set)",
        "features": {
            "TransactionAmt": 31.97, "ProductCD": "C", "card1": 15944,
            "card2": 167.0, "card3": 150.0, "card4": "mastercard",
            "card5": 226.0, "card6": "debit", "addr1": 213.0,
            "addr2": 87.0, "dist1": 15.0, "dist2": 15.0,
            "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com",
            "C1": 12, "C2": 35, "C3": 0, "C4": 9,
            "C5": 2, "C6": 4, "C7": 2, "C8": 1,
            "C9": 2, "C10": 2, "C11": 4, "C12": 4,
            "C13": 0, "C14": 1,
            "D1": 0, "D2": 0, "D3": -1, "D4": 0,
            "D5": 0, "D6": 0, "D7": 0, "D8": 0,
            "D9": 0, "D10": 0, "D11": 0, "D12": 0,
            "D13": 0, "D14": 0, "D15": 0,
            "M1": "M0", "M2": "T", "M3": "T", "M4": "T",
            "M5": "T", "M6": "T", "M7": "T", "M8": "T", "M9": "T"
        },
        "expected": "FRAUD",
        "description": "Real fraud pattern from test data - small amount, product C, known compromised card"
    },
    {
        "name": "✅ Known Legit (IEEE-CIS test set)",
        "features": {
            "TransactionAmt": 35.00, "ProductCD": "S", "card1": 6741,
            "card2": 380.0, "card3": 150.0, "card4": "visa",
            "card5": 150.0, "card6": "credit", "addr1": 172.0,
            "addr2": 87.0, "dist1": 18.0, "dist2": 18.0,
            "P_emaildomain": "protonmail.com", "R_emaildomain": "protonmail.com",
            "C1": 2, "C2": 1, "C3": 1, "C4": 4,
            "C5": 2, "C6": 1, "C7": 3, "C8": 3,
            "C9": 2, "C10": 2, "C11": 3, "C12": 2,
            "C13": 1, "C14": 1,
            "D1": 2, "D2": 2, "D3": 0, "D4": 1,
            "D5": 3, "D6": 2, "D7": 3, "D8": 2,
            "D9": 2, "D10": 3, "D11": 3, "D12": 2,
            "D13": 2, "D14": 2, "D15": 2,
            "M1": "M1", "M2": "T", "M3": "T", "M4": "T",
            "M5": "T", "M6": "T", "M7": "T", "M8": "T", "M9": "T"
        },
        "expected": "LEGIT",
        "description": "Real legit pattern - product S (service), established card"
    },
    {
        "name": "🚨 UPI High-Risk: ₹50K + New Card + Late Night",
        "features": {
            "TransactionAmt": 50000.0, "ProductCD": "W", "card1": 99999,
            "card2": 200.0, "card3": 150.0, "card4": "visa",
            "card5": 226.0, "card6": "debit", "addr1": 400.0,
            "addr2": 87.0, "dist1": 50.0, "dist2": 50.0,
            "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com",
            "C1": 50000, "C2": 1, "C3": 50000, "C4": 1,
            "C5": 1, "C6": 1, "C7": 1, "C8": 1,
            "C9": 1, "C10": 1, "C11": 1, "C12": 1,
            "C13": 1, "C14": 1,
            "D1": 10, "D2": 5, "D3": 2, "D4": 1,
            "D5": 3, "D6": 2, "D7": 3, "D8": 2,
            "D9": 2, "D10": 3, "D11": 3, "D12": 2,
            "D13": 2, "D14": 2, "D15": 2,
            "M1": "T", "M2": "T", "M3": "T", "M4": "T",
            "M5": "T", "M6": "T", "M7": "T", "M8": "T", "M9": "T"
        },
        "expected": "HIGH_RISK",
        "description": "Simulated UPI: high value, web purchase, new card - should trigger review"
    },
    {
        "name": "✅ UPI Normal: ₹500 + Known Card + Daytime",
        "features": {
            "TransactionAmt": 500.0, "ProductCD": "S", "card1": 12345,
            "card2": 380.0, "card3": 150.0, "card4": "visa",
            "card5": 150.0, "card6": "credit", "addr1": 172.0,
            "addr2": 87.0, "dist1": 18.0, "dist2": 18.0,
            "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com",
            "C1": 500, "C2": 2, "C3": 250, "C4": 1,
            "C5": 2, "C6": 1, "C7": 1, "C8": 1,
            "C9": 1, "C10": 1, "C11": 1, "C12": 1,
            "C13": 1, "C14": 1,
            "D1": 0, "D2": 0, "D3": 0, "D4": 0,
            "D5": 0, "D6": 0, "D7": 0, "D8": 0,
            "D9": 0, "D10": 0, "D11": 0, "D12": 0,
            "D13": 0, "D14": 0, "D15": 0,
            "M1": "T", "M2": "T", "M3": "T", "M4": "T",
            "M5": "T", "M6": "T", "M7": "T", "M8": "T", "M9": "T"
        },
        "expected": "LOW_RISK",
        "description": "Normal UPI: small amount, service, known card - should pass"
    }
]

def run_test(tc):
    resp = client.post("/predict", json={
        "dataset": "ieee-cis",
        "model": "lightgbm",
        "features": tc["features"]
    })
    result = resp.json()
    p = result["predictions"][0]
    score = p['fraud_score']
    pred = "FRAUD" if p['is_fraud'] else "LEGIT"
    return score, pred

print("=" * 70)
print("UPI FRAUD DETECTION - REAL-LIFE TEST CASES")
print("=" * 70)

for tc in TEST_CASES:
    score, pred = run_test(tc)
    status = "✅" if (tc["expected"] == "FRAUD" and pred == "FRAUD") or (tc["expected"] == "LEGIT" and pred == "LEGIT") else "⚠️"

    print(f"\n{tc['name']}")
    print(f"  Description: {tc['description']}")
    print(f"  Score: {score:.4f} | Prediction: {pred} | Expected: {tc['expected']} {status}")

# Batch test
print("\n" + "─" * 70)
print("BATCH TEST: Multiple Transactions")
print("─" * 70)

batch_features = {
    "features": [
        {"TransactionAmt": 100.0, "ProductCD": "W", "card1": 1001, "card4": "visa", "C1": 100, "C2": 1, "C3": 100},
        {"TransactionAmt": 5000.0, "ProductCD": "C", "card1": 1002, "card4": "mastercard", "C1": 5000, "C2": 1, "C3": 5000},
        {"TransactionAmt": 25000.0, "ProductCD": "W", "card1": 1003, "card4": "visa", "C1": 25000, "C2": 1, "C3": 25000},
        {"TransactionAmt": 75.0, "ProductCD": "S", "card1": 1004, "card4": "rupay", "C1": 75, "C2": 1, "C3": 75},
    ]
}
resp = client.post("/predict", json={"dataset": "ieee-cis", "model": "lightgbm", **batch_features})
result = resp.json()
for i, p in enumerate(result["predictions"]):
    amt = batch_features['features'][i]['TransactionAmt']
    print(f"   Txn {i+1}: ₹{amt:>8,.0f} | Score: {p['fraud_score']:.4f} | {'FRAUD' if p['is_fraud'] else 'LEGIT'}")

print("\n" + "=" * 70)
print("NOTE: Model uses threshold=0.5. For production, use Precision@K ranking.")
print("=" * 70)