import boto3
import json
import tarfile
import io

sm = boto3.client("sagemaker")
s3 = boto3.client("s3")

ACCURACY_THRESHOLD = 0.85

def handler(event, context):
    print("Incoming event:", json.dumps(event))

    job_name = event["TrainingJobName"]
    job = sm.describe_training_job(TrainingJobName=job_name)

    artifact_uri = job["ModelArtifacts"]["S3ModelArtifacts"]
    print("Artifact URI:", artifact_uri)

    if not artifact_uri.startswith("s3://"):
        raise ValueError(f"Invalid artifact URI: {artifact_uri}")

    path = artifact_uri.replace("s3://", "", 1)
    bucket, key = path.split("/", 1)

    print(f"Reading model artifact from s3://{bucket}/{key}")

    obj = s3.get_object(Bucket=bucket, Key=key)
    tar_bytes = obj["Body"].read()

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        print("Files inside model.tar.gz:", tar.getnames())

        metrics_file = tar.extractfile("metrics.json")
        if metrics_file is None:
            raise Exception("metrics.json not found inside model artifact")

        metrics = json.load(metrics_file)

    accuracy = metrics.get("accuracy", 0)

    if accuracy >= ACCURACY_THRESHOLD:
        sm.create_model_package(
            ModelPackageGroupName="ml-pipeline-models",
            InferenceSpecification={
                "Containers": [{
                    "Image": job["AlgorithmSpecification"]["TrainingImage"],
                    "ModelDataUrl": artifact_uri
                }],
                "SupportedContentTypes": ["text/csv"],
                "SupportedResponseMIMETypes": ["text/csv"]
            },
            ModelApprovalStatus="PendingManualApproval"
        )

        return {
            "status": "REGISTERED",
            "accuracy": accuracy,
            "artifact_uri": artifact_uri
        }

    return {
        "status": "REJECTED",
        "accuracy": accuracy,
        "artifact_uri": artifact_uri
    }