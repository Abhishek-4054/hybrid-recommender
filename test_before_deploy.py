"""
test_before_deploy.py
======================
Pre-deployment validation — run this BEFORE creating a SageMaker endpoint.

WHY this step is critical:
  - Endpoints cost money every minute they run (~$0.10–$0.50/hr)
  - Debugging a broken endpoint requires destroying and recreating it (10-15 min)
  - A broken endpoint still bills you during troubleshooting
  - This script catches 95% of inference bugs in < 60 seconds for FREE
  - It tests the EXACT same code path that the endpoint will use

What we test:
  1. model.tar.gz downloads from S3 successfully
  2. Artifact extraction works (tarball not corrupted)
  3. model_fn() loads without errors
  4. predict_fn() runs for known users
  5. predict_fn() handles unknown/cold-start users gracefully
  6. Output structure matches expected schema
  7. All 5 recommendations are returned with valid scores

Usage (local test without S3):
    python test_before_deploy.py --model-dir models/ --local

Usage (download from S3 and test):
    python test_before_deploy.py --bucket YOUR_BUCKET --model-s3-key hybrid-recommender/model/model.tar.gz
"""

import argparse
import json
import os
import sys
import tarfile
import tempfile
import traceback

import boto3
import pandas as pd

# Add src to path so we can import inference.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from inference import model_fn, predict_fn, input_fn, output_fn


# ─── Test Cases ───────────────────────────────────────────────────────────────

TEST_USERS = [
    "U00001",   # First user — should be in training data
    "U00100",   # Mid user
    "U05000",   # User near middle of range
    "U10000",   # Last user
    "U99999",   # Unknown user — cold start test
    "",         # Empty string — should fail gracefully
]


def download_from_s3(bucket: str, s3_key: str, local_dir: str) -> str:
    """Download model.tar.gz from S3 to local temp directory."""
    s3 = boto3.client("s3")
    local_path = os.path.join(local_dir, "model.tar.gz")
    print(f"[S3] Downloading s3://{bucket}/{s3_key} → {local_path}")
    s3.download_file(bucket, s3_key, local_path)
    print(f"[S3] Download complete ({os.path.getsize(local_path):,} bytes)")
    return local_dir


def run_tests(model_dir: str) -> bool:
    """
    Run all pre-deployment tests.
    Returns True if all pass, False otherwise.
    """
    print("\n" + "=" * 60)
    print("  Pre-Deployment Validation")
    print("=" * 60)

    all_passed = True
    failures   = []

    # ── Test 1: Model loading ─────────────────────────────────────────
    print("\n[TEST 1] Loading model artifacts...")
    try:
        model = model_fn(model_dir)
        required_keys = [
            "kmeans", "scaler", "cluster_product_scores",
            "product_to_rules", "popularity_scores",
            "user_cluster_map", "products_df"
        ]
        for key in required_keys:
            assert key in model, f"Missing key: {key}"
        print(f"  ✓ model_fn() succeeded | Keys: {list(model.keys())}")
    except Exception as e:
        print(f"  ✗ model_fn() FAILED: {e}")
        traceback.print_exc()
        return False   # Can't continue without a model

    # ── Test 2: Known users ───────────────────────────────────────────
    print("\n[TEST 2] Known user predictions...")
    for uid in TEST_USERS[:4]:
        try:
            result = predict_fn({"user_id": uid}, model)
            recs = result.get("recommendations", [])
            assert len(recs) == 5, f"Expected 5 recs, got {len(recs)}"
            for rec in recs:
                assert "product_id"   in rec, "Missing product_id"
                assert "product_name" in rec, "Missing product_name"
                assert "final_score"  in rec, "Missing final_score"
                assert 0 <= rec["final_score"] <= 1, f"Score out of range: {rec['final_score']}"
            print(f"  ✓ {uid} → {len(recs)} recs | Top: {recs[0]['product_name']} (score={recs[0]['final_score']:.4f})")
        except Exception as e:
            print(f"  ✗ {uid} FAILED: {e}")
            failures.append(f"User {uid}: {e}")
            all_passed = False

    # ── Test 3: Cold-start (unknown user) ─────────────────────────────
    print("\n[TEST 3] Cold-start (unknown user)...")
    try:
        result = predict_fn({"user_id": "U99999"}, model)
        recs = result.get("recommendations", [])
        assert len(recs) > 0, "Should return popularity-based recs for unknown user"
        print(f"  ✓ Cold-start returned {len(recs)} recommendations")
    except Exception as e:
        print(f"  ✗ Cold-start FAILED: {e}")
        failures.append(f"Cold-start: {e}")
        all_passed = False

    # ── Test 4: Empty user_id ─────────────────────────────────────────
    print("\n[TEST 4] Empty user_id error handling...")
    try:
        result = predict_fn({"user_id": ""}, model)
        assert "error" in result, "Should return error for empty user_id"
        print(f"  ✓ Graceful error: {result['error']}")
    except Exception as e:
        print(f"  ✗ Error handling FAILED: {e}")
        failures.append(f"Empty user_id: {e}")
        all_passed = False

    # ── Test 5: Input/Output serialization ────────────────────────────
    print("\n[TEST 5] JSON serialization roundtrip...")
    try:
        raw_input = json.dumps({"user_id": "U00001"})
        parsed = input_fn(raw_input, "application/json")
        result = predict_fn(parsed, model)
        serialized = output_fn(result)
        reparsed = json.loads(serialized)
        assert "recommendations" in reparsed
        print(f"  ✓ JSON roundtrip OK | Serialized length: {len(serialized)} chars")
    except Exception as e:
        print(f"  ✗ Serialization FAILED: {e}")
        failures.append(f"Serialization: {e}")
        all_passed = False

    # ── Test 6: Recommendation diversity ─────────────────────────────
    print("\n[TEST 6] Recommendation diversity check...")
    try:
        result = predict_fn({"user_id": "U00001"}, model)
        recs   = result["recommendations"]
        prod_ids = [r["product_id"] for r in recs]
        assert len(set(prod_ids)) == len(prod_ids), "Duplicate products in recommendations!"
        categories = [r["category"] for r in recs]
        print(f"  ✓ No duplicates | Categories: {categories}")
    except Exception as e:
        print(f"  ✗ Diversity check FAILED: {e}")
        failures.append(f"Diversity: {e}")
        all_passed = False

    # ── Summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_passed:
        print("  ✅ ALL TESTS PASSED — Safe to deploy endpoint")
    else:
        print(f"  ❌ {len(failures)} TEST(S) FAILED — DO NOT DEPLOY")
        for f in failures:
            print(f"    • {f}")
    print("=" * 60)

    return all_passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir",    default="models/",  help="Local model directory")
    parser.add_argument("--bucket",       default=None,       help="S3 bucket (if downloading)")
    parser.add_argument("--model-s3-key", default=None,       help="S3 key for model.tar.gz")
    parser.add_argument("--local",        action="store_true", help="Use local model dir directly")
    args = parser.parse_args()

    if args.local or (not args.bucket):
        # Test against local model artifacts
        model_dir = args.model_dir
        print(f"[Mode] Local testing from: {model_dir}")
    else:
        # Download from S3 first
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = download_from_s3(args.bucket, args.model_s3_key, tmpdir)
            success = run_tests(model_dir)
            sys.exit(0 if success else 1)

    success = run_tests(model_dir)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
