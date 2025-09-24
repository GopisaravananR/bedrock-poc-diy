import os, json, boto3
from fastapi import FastAPI
from pydantic import BaseModel
from opensearchpy import OpenSearch
from dotenv import load_dotenv

# Load .env
load_dotenv()

# -------- AWS Clients --------
bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))

opensearch = OpenSearch(
    hosts=[{"host": os.getenv("OPENSEARCH_HOST"), "port": 443}],
    http_auth=(os.getenv("OPENSEARCH_USER"), os.getenv("OPENSEARCH_PASS")),
    use_ssl=True,
    verify_certs=True,
)

INDEX_NAME = "products"

app = FastAPI()

# -------- Helper Functions --------
def embed_text(text: str):
    """Generate embeddings using Titan"""
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v1",
        body=json.dumps({"inputText": text})
    )
    result = json.loads(response["body"].read())
    return result["embedding"]

def search_opensearch(query: str, top_k=3):
    """Vector search"""
    query_vec = embed_text(query)

    search_body = {
        "size": top_k,
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vec,
                    "k": top_k
                }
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
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        contentType="application/json",
        body=json.dumps({"prompt": prompt, "max_tokens": 500})
    )

    model_response = json.loads(response["body"].read())
    return model_response

# -------- API Route --------
class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask(req: QueryRequest):
    docs = search_opensearch(req.query)
    answer = generate_response(req.query, docs)
    return {"query": req.query, "context": docs, "answer": answer}
