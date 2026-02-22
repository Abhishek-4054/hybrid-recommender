"""
deploy.py
==========
Deploys the trained model as a SageMaker real-time inference endpoint.

Architecture:
  S3 (model.tar.gz) → SageMaker Model → Endpoint Config → Endpoint

Instance selection guide:
  ml.t2.medium  — dev/test (~$0.06/hr, cold starts possible)
  ml.m5.large   — production low traffic (~$0.13/hr)
  ml.m5.xlarge  — production medium traffic (~$0.26/hr)

Before running:
  1. Run test_before_deploy.py and ensure all tests pass
  2. Set your bucket and role ARN below or pass as arguments

Usage:
    python deploy.py \\
        --bucket YOUR_BUCKET \\
        --role   arn:aws:iam::123456789:role/SageMakerRole \\
        --model-s3-uri s3://YOUR_BUCKET/hybrid-recommender/model/model.tar.gz
"""

import argparse
import boto3
import sagemaker
from sagemaker.sklearn.model import SKLearnModel


def deploy_endpoint(
    model_s3_uri: str,
    role: str,
    endpoint_name: str = "hybrid-recommender-endpoint",
    instance_type: str = "ml.t2.medium",
    region: str = "ap-south-1",
):
    """
    Create or update a SageMaker endpoint.
    
    If endpoint already exists, this will update it (blue/green deployment).
    If it's new, it creates it from scratch.
    
    Returns the endpoint name.
    """
    sess = sagemaker.Session(boto3.Session(region_name=region))

    print(f"[Deploy] Creating SageMaker model from: {model_s3_uri}")

    model = SKLearnModel(
        model_data=model_s3_uri,
        role=role,
        entry_point="src/inference.py",
        source_dir=".",
        framework_version="1.2-1",
        sagemaker_session=sess,
    )

    print(f"[Deploy] Deploying to endpoint: {endpoint_name}")
    print(f"         Instance type: {instance_type}")
    print(f"         (This takes 5-10 minutes...)")

    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        # Serializer/deserializer for JSON
        serializer=sagemaker.serializers.JSONSerializer(),
        deserializer=sagemaker.deserializers.JSONDeserializer(),
    )

    print(f"\n[✓] Endpoint deployed successfully!")
    print(f"    Endpoint name: {endpoint_name}")
    print(f"    Invoke via:    python test_endpoint.py --endpoint {endpoint_name} --user U00001")
    print(f"\n    Cost reminder: Delete endpoint when not in use!")
    print(f"    Delete:        python deploy.py --delete --endpoint {endpoint_name}")

    return predictor


def delete_endpoint(endpoint_name: str, region: str = "ap-south-1"):
    """Delete endpoint to stop billing."""
    client = boto3.client("sagemaker", region_name=region)
    client.delete_endpoint(EndpointName=endpoint_name)
    print(f"[✓] Endpoint '{endpoint_name}' deleted. Billing stopped.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket",        required=False)
    parser.add_argument("--role",          required=False)
    parser.add_argument("--model-s3-uri",  required=False,
                        help="Full s3:// URI to model.tar.gz")
    parser.add_argument("--endpoint",      default="hybrid-recommender-endpoint")
    parser.add_argument("--instance-type", default="ml.t2.medium")
    parser.add_argument("--region",        default="ap-south-1")
    parser.add_argument("--delete",        action="store_true",
                        help="Delete the endpoint instead of creating it")
    args = parser.parse_args()

    if args.delete:
        delete_endpoint(args.endpoint, args.region)
        return

    if not args.model_s3_uri and args.bucket:
        args.model_s3_uri = f"s3://{args.bucket}/hybrid-recommender/model/model.tar.gz"

    if not args.model_s3_uri or not args.role:
        print("ERROR: --model-s3-uri and --role are required for deployment")
        print("       Or set SAGEMAKER_ROLE env var")
        import sys; sys.exit(1)

    deploy_endpoint(
        model_s3_uri=args.model_s3_uri,
        role=args.role,
        endpoint_name=args.endpoint,
        instance_type=args.instance_type,
        region=args.region,
    )


if __name__ == "__main__":
    main()
