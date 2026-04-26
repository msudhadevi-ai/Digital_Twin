import os
import json
import boto3
from botocore.exceptions import ClientError, EndpointConnectionError

region = os.getenv("AWS_REGION", "us-east-1")
model_id = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

client = boto3.client("bedrock-runtime", region_name=region)

try:
    response = client.invoke_model(
        modelId=model_id,
        contentType="application/json",
        body=json.dumps({"inputText": "Hello, can I reach Bedrock from this region?"}).encode("utf-8"),
    )
    body = response["body"].read().decode("utf-8")
    print("Bedrock reachable in region:", region)
    print("Model:", model_id)
    print("Response:", body)

except EndpointConnectionError as e:
    print("Bedrock endpoint not reachable in this region.")
    print("Details:", str(e))

except ClientError as e:
    code = e.response["Error"]["Code"]
    message = e.response["Error"]["Message"]
    print("Bedrock call reached the region, but failed.")
    print("Error code:", code)
    print("Error message:", message)