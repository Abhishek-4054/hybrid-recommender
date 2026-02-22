"""
test_endpoint.py
=================
Tests the live SageMaker endpoint via boto3 (no SageMaker SDK needed).

This simulates what API Gateway + Lambda will do in production.
Run this from terminal after deploying the endpoint.

Usage:
    python test_endpoint.py --endpoint hybrid-recommender-endpoint --user U00001
    python test_endpoint.py --endpoint hybrid-recommender-endpoint --batch
"""

import argparse
import boto3
import json
import time


def invoke_endpoint(endpoint_name: str, user_id: str, region: str = "ap-south-1") -> dict:
    """
    Invoke SageMaker endpoint and return parsed JSON response.
    Uses low-level boto3 client (same as Lambda function will use).
    """
    client = boto3.client("sagemaker-runtime", region_name=region)

    payload = json.dumps({"user_id": user_id})

    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=payload,
    )

    result = json.loads(response["Body"].read().decode("utf-8"))
    return result


def print_recommendations(result: dict):
    """Pretty-print recommendation results."""
    print(f"\n{'='*60}")
    print(f"  User: {result.get('user_id')} | Cluster: {result.get('cluster_id')}")
    print(f"{'='*60}")
    recs = result.get("recommendations", [])
    if not recs:
        print(f"  Error: {result.get('error', 'Unknown error')}")
        return

    print(f"  Top {len(recs)} Recommendations:\n")
    for i, rec in enumerate(recs, 1):
        print(f"  {i}. {rec['product_name']}")
        print(f"     Category: {rec['category']} | Price: ₹{rec['price']:,.0f}")
        print(f"     Score: {rec['final_score']:.4f}")
        print(f"       ├─ Cluster:     {rec['cluster_score']:.4f} × 0.30")
        print(f"       ├─ Association: {rec['association_score']:.4f} × 0.35")
        print(f"       ├─ Popularity:  {rec['popularity_score']:.4f} × 0.20")
        print(f"       ├─ Time Decay:  {rec['time_decay']:.4f} × 0.10")
        print(f"       └─ Region Boost:{rec['region_boost']:.4f} × 0.05")
        print()


def batch_test(endpoint_name: str, region: str):
    """Run a batch of test cases and report latency."""
    test_users = ["U00001", "U00100", "U01000", "U05000", "U10000", "U99999"]
    
    print(f"\n{'='*60}")
    print(f"  Batch Test — Endpoint: {endpoint_name}")
    print(f"{'='*60}")

    latencies = []
    for uid in test_users:
        start = time.time()
        try:
            result = invoke_endpoint(endpoint_name, uid, region)
            latency = (time.time() - start) * 1000
            latencies.append(latency)
            recs = result.get("recommendations", [])
            status = f"✓ {len(recs)} recs" if recs else f"✗ {result.get('error','err')}"
            print(f"  {uid}: {status} | {latency:.0f}ms")
        except Exception as e:
            latency = (time.time() - start) * 1000
            print(f"  {uid}: ✗ EXCEPTION: {e} | {latency:.0f}ms")

    if latencies:
        print(f"\n  Latency p50: {sorted(latencies)[len(latencies)//2]:.0f}ms")
        print(f"  Latency p95: {sorted(latencies)[int(len(latencies)*0.95)]:.0f}ms")
        print(f"  Latency max: {max(latencies):.0f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="hybrid-recommender-endpoint")
    parser.add_argument("--user",     default="U00001")
    parser.add_argument("--region",   default="ap-south-1")
    parser.add_argument("--batch",    action="store_true", help="Run batch latency test")
    args = parser.parse_args()

    if args.batch:
        batch_test(args.endpoint, args.region)
    else:
        print(f"Invoking endpoint: {args.endpoint} for user: {args.user}")
        result = invoke_endpoint(args.endpoint, args.user, args.region)
        print_recommendations(result)


if __name__ == "__main__":
    main()
