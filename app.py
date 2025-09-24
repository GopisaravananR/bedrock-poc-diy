import os, json, boto3, asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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

app = FastAPI(
    title="RAG Kitchen Assistant API",
    description="AI-powered kitchen product recommendation system using RAG",
    version="1.0.0"
)

# Add CORS middleware to allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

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

def clean_context_for_frontend(context: list):
    """Remove embeddings and other unwanted data from context"""
    cleaned = []
    for item in context:
        cleaned_item = {}
        # Only include user-friendly fields
        for key, value in item.items():
            if key not in ['embedding', '_id', '_score', '_index', '_type']:
                cleaned_item[key] = value
        cleaned.append(cleaned_item)
    return cleaned

def generate_response(query: str, context: list):
    """Generate HTML response using intelligent RAG prompt"""
    # Clean context for better readability (remove embeddings, etc.)
    clean_context = clean_context_for_frontend(context)
    context_str = json.dumps(clean_context, indent=2) if clean_context else "No specific context available."

    # Use the intelligent RAG prompt template with product display formatting
    prompt = f"""You are an AI assistant that provides helpful, CONCISE answers. You must adapt your response based on whether context is available.

CONTEXT ANALYSIS:
- If context is provided: Use it as your primary source for specific, detailed answers
- If context is empty/minimal: Determine if the query is a greeting/general question or requires specific information

NO CONTEXT RESPONSE GUIDELINES:
1. For GREETINGS (hi, hello, how are you, etc.): Respond with "Hello! How can I assist you today?" only
2. For GENERAL QUESTIONS (what can you do, help, etc.): Explain your capabilities briefly
3. For SPECIFIC QUESTIONS (about topics, data, analysis): Say "I don't have enough information" and suggest rephrasing or being more specific

RESPONSE GUIDELINES:
1. Keep answers brief and to the point - avoid lengthy explanations
2. Use the provided context as your primary source when available
3. Always end with 2 relevant follow-up question SUGGESTIONS

CRITICAL HTML FORMATTING RULES:

1. HTML Only Output: Use only HTML tags. NO markdown syntax. Start directly with an HTML tag.

2. Structure Requirements:
   - Paragraphs: <p style="line-height: 1.8;">
   - Lists: <ul style="list-style-type: disc; margin-left: 0; padding-left: 25px;line-height: 1.8;">
   - List Items: <li style="font-weight: normal;margin-left: 4px; margin-bottom: 5px;line-height: 1.8;">
   - Bold text: <strong>text</strong>
   - Spacing: <div style="height: 10px;"></div>

3. PRODUCT DISPLAY FORMATTING (CRITICAL):
   When showing product information, use this EXACT format:

   <div style="border: 1px solid #eaeaea; border-radius: 8px; padding: 12px; background: #ffffff; max-width: 100%; margin-bottom: 16px;">
     <div style="display: flex; margin-bottom: 12px;">
       <span style="background: #FFFB8C; color: #333333; font-weight: 500; font-size: 14px; margin-right: 12px; border-radius: 12px;padding: 2px 8px">BRAND_NAME</span>
       <span style="background: #e8f5e9; color: #2E7D32; padding: 1px 8px; border-radius: 12px; font-size: 13px;">CATEGORY_NAME</span>
     </div>
     <div style="display: flex; gap: 16px;">
       <div style="width: 100px; height: 100px; flex: 0 0 100px; max-width: 100px;">
         <img src="IMAGE_URL" alt="PRODUCT_NAME" style="width: 100%; height: 100%; object-fit: contain; border-radius: 6px;" />
       </div>
       <div style="flex: 1; min-width: 0;">
         <h2 style="font-size: 15px; font-weight: 500; margin: 0 0 6px 0; line-height: 1.4; color: #0066CC;">
           <a href="PRODUCT_URL" target="_blank" rel="noopener noreferrer" style="color: inherit; text-decoration: none;">PRODUCT_NAME</a>
         </h2>
         <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px;">
           <div style="color: #FF9900; font-size: 13px; white-space: nowrap;">★★★★☆</div>
           <span style="color: #666666; font-size: 13px; white-space: nowrap;">RATING_COUNT ratings</span>
         </div>
         <div style="font-size: 15px; font-weight: 500; margin-bottom: 6px;">From $PRICE</div>
         <p style="font-size: 13px; color: #666666; margin: 0; line-height: 1.4;">DESCRIPTION</p>
       </div>
     </div>
   </div>

   IMPORTANT: Replace BRAND_NAME, CATEGORY_NAME, IMAGE_URL, PRODUCT_NAME, PRODUCT_URL, RATING_COUNT, PRICE, and DESCRIPTION with actual values from the context.

4. MANDATORY Follow-up Question Suggestions Format (EXACTLY as shown):
<h4 style="font-weight: bold; font-size: 15px; margin-bottom: 5px;line-height: 1.8;">🤔 Follow-up Questions</h4>
<ul style="list-style-type: disc; margin-left: 0; line-height: 1.8;">
  <li style="font-weight: normal; list-style-type: none; margin-bottom: 8px;">
    <button class="followup-btn" onclick="handleFollowUpClick(this)" style="background: rgba(0, 145, 185, 0.05); border: 1px solid #0091B9; border-radius: 6px; color: #0091B9; width: 100%; display: flex; align-items: center; text-align: left; outline: none; gap: 8px; padding: 8px 12px;">
      <span>📊</span>
      <span style="flex: 1;">What are the specific features of this kitchen tool?</span>
    </button>
  </li>
  <li style="font-weight: normal; list-style-type: none; margin-bottom: 8px;">
    <button class="followup-btn" onclick="handleFollowUpClick(this)" style="background: rgba(0, 145, 185, 0.05); border: 1px solid #0091B9; border-radius: 6px; color: #0091B9; width: 100%; display: flex; align-items: center; text-align: left; outline: none; gap: 8px; padding: 8px 12px;">
      <span>🔍</span>
      <span style="flex: 1;">How does this compare to similar products?</span>
    </button>
  </li>
</ul>

Context:
{context_str}

Question: {query}

FOLLOW-UP QUESTION INSTRUCTIONS:
Create 2 follow-up question suggestions that:
- Sound like questions the USER would naturally want to ask next
- Are DIRECTLY answerable from the current context/documents
- Help the user explore specific details available in the provided context
- Make the user think "Yes, I'd like to know that too!"
- MUST be questions you can answer with the given context (no "I don't have enough information")

CRITICAL: Only suggest questions where the answer exists in the current context!

Analyze the query type and context availability. If no context and it's a greeting, respond with exactly "Hello! How can I assist you today?" only. If no context and it's a specific question, say you need more information. If context is available, provide a detailed answer AND create follow-up suggestions that are answerable from the same context using the mandatory format above."""

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        contentType="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1000,  # Increased for HTML formatting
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

# -------- API Routes --------
@app.get("/")
def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG Kitchen Assistant API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "ask": "POST /ask - Ask for product recommendations with streaming response",
            "health": "GET /health - Health check",
            "docs": "GET /docs - API documentation"
        },
        "streaming_info": {
            "description": "Real-time streaming responses with product displays",
            "format": "Server-Sent Events (SSE)",
            "example": "curl -N -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{\"query\":\"What kitchen tools do you recommend?\"}'"
        }
    }

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "RAG Kitchen Assistant",
        "timestamp": "2024-09-24"
    }

class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
async def ask(req: QueryRequest):
    """Ask for kitchen product recommendations with streaming response"""
    async def generate_stream():
        try:
            # Send initial status
            yield f"data: {json.dumps({'type': 'status', 'message': 'Searching products...'})}\n\n"
            await asyncio.sleep(0.1)
            
            # Search for documents
            docs = search_opensearch(req.query)
            clean_docs = clean_context_for_frontend(docs)
            
            # Send search results
            yield f"data: {json.dumps({'type': 'context', 'products_found': len(docs), 'products': clean_docs})}\n\n"
            await asyncio.sleep(0.1)
            
            # Send generating status
            yield f"data: {json.dumps({'type': 'status', 'message': 'Generating response...'})}\n\n"
            await asyncio.sleep(0.1)
            
            # Generate AI response
            answer = generate_response(req.query, docs)
            
            # Stream the answer text
            yield f"data: {json.dumps({'type': 'answer_start'})}\n\n"
            await asyncio.sleep(0.1)
            
            # Stream text word by word for that real-time typing feel
            words = str(answer).split()
            for i, word in enumerate(words):
                if i > 0:
                    yield f"data: {json.dumps({'type': 'token', 'content': ' ' + word})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'token', 'content': word})}\n\n"
                await asyncio.sleep(0.05)  # Typing speed - adjust as needed
            
            # Send completion
            yield f"data: {json.dumps({'type': 'done', 'query': req.query})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Cache-Control"
        }
    )
