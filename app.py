import os, json, boto3
from fastapi import FastAPI
from pydantic import BaseModel
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
from dotenv import load_dotenv

# Load .env
load_dotenv()

# -------- AWS Clients --------
bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))

opensearch_host = os.getenv("OPENSEARCH_HOST")

# Determine if this is OpenSearch Serverless (AOSS) or managed OpenSearch
is_serverless = ".aoss." in opensearch_host
aws_service = "aoss" if is_serverless else "es"

# Create AWS4Auth for authentication
aws_auth = AWS4Auth(
    os.getenv("AWS_ACCESS_KEY_ID"),
    os.getenv("AWS_SECRET_ACCESS_KEY"),
    os.getenv("AWS_REGION"),
    aws_service
)

opensearch = OpenSearch(
    hosts=[{"host": opensearch_host, "port": 443}],
    http_auth=aws_auth,
    use_ssl=True,
    verify_certs=True,
    connection_class=RequestsHttpConnection
)

INDEX_NAME = os.getenv("INDEX_NAME", "products")

app = FastAPI()

# -------- Helper Functions --------
def embed_text(text: str):
    """Generate embeddings using Titan"""
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": text})
    )
    result = json.loads(response["body"].read())
    return result["embedding"]

def search_opensearch(query: str, top_k=3):
    """Text-based search (fallback for OpenSearch Serverless)"""
    # Use text search instead of vector search for OpenSearch Serverless compatibility
    search_body = {
        "size": top_k,
        "query": {
            "multi_match": {
                "query": query,
                "fields": ["title^2", "description", "category"],
                "type": "best_fields",
                "fuzziness": "AUTO"
            }
        }
    }
    results = opensearch.search(index=INDEX_NAME, body=search_body)
    return [hit["_source"] for hit in results["hits"]["hits"]]

def generate_response(query: str, context: list):
    """Claude 3 generation"""
    context_str = json.dumps(context, indent=2)

    prompt = f"""
    You are a helpful shopping assistant for Pampered Chef.

    User asked: "{query}"

    Context from knowledge base:
    {context_str}

    Rules:
    - If it's a product query, return JSON with:
      title, price, rating, url, image, description
    - If it's a FAQ query, return JSON with:
      answer, source
    - Do not hallucinate.
    """

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        contentType="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        })
    )

    model_response = json.loads(response["body"].read())
    # Extract the text content from Claude 3.5 response format
    if "content" in model_response and len(model_response["content"]) > 0:
        return model_response["content"][0].get("text", model_response)
    return model_response

# -------- API Route --------
class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask(req: QueryRequest):
    docs = search_opensearch(req.query)
    answer = generate_response(req.query, docs)
    return {"query": req.query, "context": docs, "answer": answer}
