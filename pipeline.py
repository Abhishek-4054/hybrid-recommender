"""
pipeline.py
============
SageMaker Pipelines — End-to-End ML Workflow Automation

This orchestrates three SageMaker steps:
  Step 1: ProcessingJob  → run feature engineering (sagemaker.sklearn processor)
  Step 2: TrainingJob    → run model training on processed features
  Step 3: RegisterModel  → register model in SageMaker Model Registry

WHY SageMaker Pipelines?
  - Reproducibility: every run is tracked with params + artifacts
  - Automation: retrain nightly with new data via EventBridge trigger
  - Auditability: lineage tracking from raw data → deployed model
  - Parallel execution support for larger pipelines

Before running:
  pip install sagemaker boto3
  aws configure  (set your AWS credentials + region)
  
  Upload data to S3:
    aws s3 cp data/ s3://YOUR_BUCKET/hybrid-recommender/data/ --recursive

Usage:
    python pipeline.py --bucket YOUR_S3_BUCKET --role YOUR_SAGEMAKER_ROLE_ARN
"""

import argparse
import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.parameters import ParameterString
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.inputs import TrainingInput
from sagemaker.workflow.model_step import ModelStep
from sagemaker.model import Model


def create_pipeline(
    bucket: str,
    role: str,
    region: str = "ap-south-1",
    pipeline_name: str = "HybridRecommenderPipeline",
):
    """
    Build and return the SageMaker Pipeline object.
    """
    sess = sagemaker.Session(boto3.Session(region_name=region))
    
    # ── Pipeline Parameters (can be overridden at runtime) ────────────────────
    input_data_uri = ParameterString(
        name="InputDataUri",
        default_value=f"s3://{bucket}/hybrid-recommender/data/",
    )
    model_output_uri = ParameterString(
        name="ModelOutputUri",
        default_value=f"s3://{bucket}/hybrid-recommender/model/",
    )

    # ── Step 1: Feature Engineering ProcessingJob ─────────────────────────────
    # Uses SKLearn container — no custom Docker needed for simple sklearn workloads
    sklearn_processor = SKLearnProcessor(
        framework_version="1.2-1",
        instance_type="ml.m5.large",    # Cost-effective for CPU preprocessing
        instance_count=1,
        role=role,
        sagemaker_session=sess,
    )

    feature_step = ProcessingStep(
        name="FeatureEngineering",
        processor=sklearn_processor,
        code="src/feature_engineering.py",
        inputs=[
            ProcessingInput(
                source=input_data_uri,
                destination="/opt/ml/processing/input",
            )
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination=f"s3://{bucket}/hybrid-recommender/features/",
                output_name="features",
            )
        ],
        # Override main() to point to SM paths
        job_arguments=[
            "--data-dir", "/opt/ml/processing/input",
            "--output-dir", "/opt/ml/processing/output",
        ],
    )

    # ── Step 2: Model Training ────────────────────────────────────────────────
    # SKLearn estimator packages src/ and runs train.py
    sklearn_estimator = SKLearn(
        entry_point="src/train.py",
        source_dir=".",                     # Upload entire project to SageMaker
        framework_version="1.2-1",
        instance_type="ml.m5.xlarge",       # More RAM for FP-Growth
        instance_count=1,
        role=role,
        sagemaker_session=sess,
        output_path=model_output_uri,
        hyperparameters={
            "data-dir":  "/opt/ml/input/data/training",
            "model-dir": "/opt/ml/model",
        },
        # Dependencies: install mlxtend for FP-Growth
        dependencies=["requirements.txt"],
    )

    train_step = TrainingStep(
        name="TrainHybridRecommender",
        estimator=sklearn_estimator,
        inputs={
            "training": TrainingInput(
                s3_data=feature_step.properties.ProcessingOutputConfig
                        .Outputs["features"].S3Output.S3Uri,
                content_type="text/csv",
            )
        },
    )

    # ── Step 3: Register Model ────────────────────────────────────────────────
    model = Model(
        image_uri=sklearn_estimator.training_image_uri(region=region),
        model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        entry_point="src/inference.py",
        source_dir=".",
        sagemaker_session=sess,
    )

    register_step = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            model_package_group_name="HybridRecommenderGroup",
            approval_status="PendingManualApproval",  # Review before deploy
        ),
    )

    # ── Assemble Pipeline ─────────────────────────────────────────────────────
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[input_data_uri, model_output_uri],
        steps=[feature_step, train_step, register_step],
        sagemaker_session=sess,
    )

    return pipeline


def main():
    parser = argparse.ArgumentParser(description="Create and run SageMaker Pipeline")
    parser.add_argument("--bucket", required=True, help="S3 bucket name")
    parser.add_argument("--role",   required=True, help="SageMaker execution role ARN")
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--run",    action="store_true", help="Execute pipeline immediately")
    args = parser.parse_args()

    print(f"Building pipeline: HybridRecommenderPipeline")
    print(f"  Bucket: {args.bucket}")
    print(f"  Region: {args.region}")

    pipeline = create_pipeline(
        bucket=args.bucket,
        role=args.role,
        region=args.region,
    )

    # Upsert (create or update) the pipeline definition in SageMaker
    pipeline.upsert(role_arn=args.role)
    print("[✓] Pipeline registered in SageMaker")

    if args.run:
        execution = pipeline.start()
        print(f"[✓] Pipeline execution started: {execution.arn}")
        print("    Monitor at: https://console.aws.amazon.com/sagemaker/home#/pipelines")
        execution.wait()
        print("[✓] Pipeline execution complete")


if __name__ == "__main__":
    main()
