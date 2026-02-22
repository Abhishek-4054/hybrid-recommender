"""
lambda_function.py
===================
AWS Lambda function — bridges API Gateway HTTP requests to SageMaker endpoint.

Architecture:
  User/App
    │  HTTP GET /recommend?user_id=U00001
    ▼
  API Gateway (REST API)
    │  Proxy integration
    ▼
  Lambda (this file)
    │  boto3 → SageMaker Runtime
    ▼
  SageMaker Endpoint
    │  Hybrid Recommendation Engine
    ▼
  JSON Response

Setup Steps:
  1. Create Lambda function in AWS Console
  2. Copy this code into the function
  3. Set environment variable: ENDPOINT_NAME = hybrid-recommender-endpoint
  4. Attach IAM policy: AmazonSageMakerFullAccess (or least-privilege below)
  5. Create API Gateway → REST API → Resource /recommend → GET method
  6. Set integration: Lambda Proxy → this function
  7. Deploy to stage 'prod'

Least-privilege IAM policy for Lambda:
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "sagemaker:InvokeEndpoint",
    "Resource": "arn:aws:sagemaker:REGION:ACCOUNT:endpoint/hybrid-recommender-endpoint"
  }]
}
"""

import json
import os
import boto3

# ─── Config (set via Lambda env vars) ────────────────────────────────────────
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "hybrid-recommender-endpoint")
REGION        = os.environ.get("AWS_REGION", "ap-south-1")

# Reuse boto3 client across warm invocations (Lambda container reuse)
sagemaker_client = boto3.client("sagemaker-runtime", region_name=REGION)


def lambda_handler(event: dict, context) -> dict:
    """
    Main Lambda handler.
    
    Supports two invocation patterns:
    1. API Gateway GET /recommend?user_id=U00001
    2. API Gateway POST /recommend  body: {"user_id": "U00001"}
    3. Direct Lambda invocation: {"user_id": "U00001"}
    """

    # ── Parse user_id from request ─────────────────────────────────────────────
    user_id = None

    # GET query params
    if "queryStringParameters" in event and event["queryStringParameters"]:
        user_id = event["queryStringParameters"].get("user_id")

    # POST body
    if not user_id and "body" in event and event["body"]:
        try:
            body = json.loads(event["body"])
            user_id = body.get("user_id")
        except (json.JSONDecodeError, TypeError):
            pass

    # Direct invocation
    if not user_id:
        user_id = event.get("user_id")

    # ── Validate ───────────────────────────────────────────────────────────────
    if not user_id:
        return _response(400, {"error": "user_id is required (query param or JSON body)"})

    user_id = str(user_id).strip()
    if not user_id.startswith("U") or not user_id[1:].isdigit():
        return _response(400, {"error": f"Invalid user_id format: '{user_id}'. Expected 'U00001'"})

    # ── Invoke SageMaker ────────────────────────────────────────────────────────
    try:
        sm_response = sagemaker_client.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"user_id": user_id}),
        )

        result = json.loads(sm_response["Body"].read().decode("utf-8"))

        # Clean up internal scoring details for API consumers (optional)
        recommendations = []
        for rec in result.get("recommendations", []):
            recommendations.append({
                "product_id":   rec["product_id"],
                "product_name": rec["product_name"],
                "category":     rec["category"],
                "price":        rec["price"],
                "brand":        rec.get("brand", ""),
                "score":        round(rec["final_score"], 4),
            })

        return _response(200, {
            "user_id":         user_id,
            "cluster_id":      result.get("cluster_id"),
            "recommendations": recommendations,
            "count":           len(recommendations),
        })

    except sagemaker_client.exceptions.ModelError as e:
        return _response(500, {"error": f"Model inference error: {str(e)}"})

    except Exception as e:
        return _response(500, {"error": f"Internal error: {str(e)}"})


def _response(status_code: int, body: dict) -> dict:
    """
    Build API Gateway-compatible response.
    CORS headers included for browser clients.
    """
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",  # Restrict in production
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        },
        "body": json.dumps(body),
    }


# ─── Local test harness ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate API Gateway GET event
    test_event = {
        "queryStringParameters": {"user_id": "U00001"},
        "body": None,
    }
    result = lambda_handler(test_event, None)
    print(json.dumps(json.loads(result["body"]), indent=2))
