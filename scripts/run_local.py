"""
scripts/run_local.py
=====================
Run the complete pipeline locally (no AWS required).
Perfect for:
  - Development and testing
  - Running in Jupyter/Colab
  - GitHub demo without cloud costs

Steps:
  1. Generate dataset
  2. Run feature engineering
  3. Train all models
  4. Run pre-deploy tests
  5. Show sample recommendations

Usage:
    python scripts/run_local.py

Or in Jupyter:
    %run scripts/run_local.py
"""

import os
import sys
import json

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

print("=" * 65)
print("  Hybrid Recommender — Full Local Pipeline")
print("  (No AWS required)")
print("=" * 65)

# ── Step 1: Generate Dataset ──────────────────────────────────────────────────
print("\n[STEP 1/4] Generating Dataset...")
os.chdir(ROOT)  # Ensure relative paths work

from data.generate_dataset import generate_products, generate_users, generate_transactions
import pandas as pd

os.makedirs("data", exist_ok=True)
products_df = generate_products()
users_df    = generate_users()
txn_df      = generate_transactions(users_df, products_df)

products_df.to_csv("data/products.csv",     index=False)
users_df.to_csv("data/users.csv",           index=False)
txn_df.to_csv("data/transactions.csv",      index=False)
print("  ✓ Dataset saved to data/")

# ── Step 2: Feature Engineering ──────────────────────────────────────────────
print("\n[STEP 2/4] Feature Engineering...")
from src.feature_engineering import build_feature_matrix

features = build_feature_matrix(users_df, txn_df)
features.to_csv("data/user_features.csv", index=False)
print("  ✓ Features saved to data/user_features.csv")

# ── Step 3: Train Models ──────────────────────────────────────────────────────
print("\n[STEP 3/4] Training Models...")
from src.train import main as train_main

os.makedirs("models", exist_ok=True)
train_main(data_dir="data/", model_dir="models/")
print("  ✓ Models saved to models/")

# ── Step 4: Pre-Deploy Tests ──────────────────────────────────────────────────
print("\n[STEP 4/4] Running Pre-Deploy Tests...")
from src.inference import model_fn, predict_fn

model = model_fn("models/")
passed = 0

for uid in ["U00001", "U00100", "U05000"]:
    result = predict_fn({"user_id": uid}, model)
    recs   = result.get("recommendations", [])
    if len(recs) == 5:
        passed += 1

print(f"  ✓ {passed}/3 user prediction tests passed")

# ── Sample Recommendations ────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SAMPLE RECOMMENDATIONS")
print("=" * 65)

for uid in ["U00001", "U01000", "U09999"]:
    result = predict_fn({"user_id": uid}, model)
    print(f"\n  User: {uid} (Cluster {result.get('cluster_id')})")
    print(f"  {'Product':<40} {'Category':<18} {'Price':>10}  Score")
    print(f"  {'-'*80}")
    for rec in result["recommendations"]:
        name  = rec["product_name"][:38]
        cat   = rec["category"][:16]
        price = f"₹{rec['price']:>9,.0f}"
        score = f"{rec['final_score']:.4f}"
        print(f"  {name:<40} {cat:<18} {price}  {score}")

print("\n" + "=" * 65)
print("  ✅ Full local pipeline complete!")
print("=" * 65)
print("\nNext steps:")
print("  • Review data/ and models/ directories")
print("  • Open notebooks/exploration.ipynb for analysis")
print("  • Configure AWS and run: python pipeline.py --bucket YOUR_BUCKET --role YOUR_ROLE --run")
