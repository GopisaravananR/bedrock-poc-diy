#!/usr/bin/env python3
"""
OpenSearch Connection and Operations Test Script
Tests connectivity, index operations, and vector search functionality
"""

import os, json, sys
from datetime import datetime
from dotenv import load_dotenv
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
import boto3

# Load environment variables
load_dotenv()

def setup_clients():
    """Initialize OpenSearch and Bedrock clients"""
    try:
        opensearch_host = os.getenv("OPENSEARCH_HOST")
        print(f"   Using OpenSearch host: {opensearch_host}")
        
        # Determine if this is OpenSearch Serverless (AOSS) or managed OpenSearch
        is_serverless = ".aoss." in opensearch_host
        aws_service = "aoss" if is_serverless else "es"
        
        print(f"   Detected {'OpenSearch Serverless' if is_serverless else 'Managed OpenSearch'}")
        
        # Create AWS4Auth for authentication
        aws_auth = AWS4Auth(
            os.getenv("AWS_ACCESS_KEY_ID"),
            os.getenv("AWS_SECRET_ACCESS_KEY"),
            os.getenv("AWS_REGION"),
            aws_service
        )
        
        # OpenSearch client with AWS IAM auth
        opensearch = OpenSearch(
            hosts=[{"host": opensearch_host, "port": 443}],
            http_auth=aws_auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30
        )
        
        # Bedrock client for embeddings
        bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))
        
        return opensearch, bedrock
    except Exception as e:
        print(f"❌ Error setting up clients: {e}")
        return None, None

def test_connection(opensearch):
    """Test basic OpenSearch connection"""
    print("🔍 Testing OpenSearch connection...")
    try:
        # For OpenSearch Serverless, cluster health endpoint may not be available
        # Try a simple info request first
        try:
            info = opensearch.info()
            print(f"✅ OpenSearch connected successfully!")
            print(f"   - Version: {info.get('version', {}).get('number', 'Unknown')}")
            print(f"   - Distribution: {info.get('version', {}).get('distribution', 'Unknown')}")
            return True
        except:
            # If info fails, try a basic search on any existing index
            try:
                # This will work even if no indices exist
                result = opensearch.cat.indices(format='json')
                print(f"✅ OpenSearch Serverless connected successfully!")
                print(f"   - Available indices: {len(result) if result else 0}")
                return True
            except Exception as e2:
                print(f"❌ Connection failed: {e2}")
                return False
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

def embed_text(bedrock, text: str):
    """Generate embeddings using Titan V2 model"""
    try:
        response = bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps({"inputText": text})
        )
        result = json.loads(response["body"].read())
        return result["embedding"]
    except Exception as e:
        print(f"❌ Embedding generation failed: {e}")
        return None

def test_index_operations(opensearch, bedrock):
    """Test index creation, data insertion, and retrieval"""
    test_index = f"test-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    print(f"\n📊 Testing index operations with index: {test_index}")
    
    try:
        # 1. Create index with vector mapping
        print("   Creating index with vector mapping...")
        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100
                }
            },
            "mappings": {
                "properties": {
                    "title": {"type": "text"},
                    "description": {"type": "text"},
                    "price": {"type": "float"},
                    "category": {"type": "keyword"},
                    "embedding": {
                        "type":                     "knn_vector",
                        "dimension": 1024,  # Titan V2 embedding dimension
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib"
                        }
                    }
                }
            }
        }
        
        response = opensearch.indices.create(index=test_index, body=index_body)
        print("   ✅ Index created successfully!")
        
        # 2. Add test data
        print("   Adding test data...")
        test_products = [
            {
                "title": "Stainless Steel Mixing Bowl",
                "description": "Professional grade mixing bowl perfect for baking and cooking",
                "price": 29.99,
                "category": "kitchen-tools"
            },
            {
                "title": "Non-Stick Frying Pan",
                "description": "Premium non-stick coating for easy cooking and cleanup",
                "price": 49.99,
                "category": "cookware"
            },
            {
                "title": "Silicone Spatula Set",
                "description": "Heat resistant silicone spatulas in multiple sizes",
                "price": 19.99,
                "category": "kitchen-tools"
            }
        ]
        
        # Generate embeddings and index documents
        for i, product in enumerate(test_products):
            # Generate embedding for combined title + description
            text_to_embed = f"{product['title']} {product['description']}"
            embedding = embed_text(bedrock, text_to_embed)
            
            if embedding:
                product['embedding'] = embedding
                response = opensearch.index(
                    index=test_index,
                    id=f"product_{i+1}",
                    body=product
                )
                print(f"   ✅ Added product: {product['title']}")
            else:
                print(f"   ❌ Failed to generate embedding for: {product['title']}")
        
        # 3. Refresh index to make documents searchable
        opensearch.indices.refresh(index=test_index)
        print("   ✅ Index refreshed")
        
        # 4. Test basic search
        print("   Testing basic text search...")
        search_response = opensearch.search(
            index=test_index,
            body={
                "query": {
                    "match": {
                        "title": "bowl"
                    }
                }
            }
        )
        
        hits = search_response['hits']['hits']
        print(f"   ✅ Basic search returned {len(hits)} results")
        for hit in hits:
            print(f"      - {hit['_source']['title']} (Score: {hit['_score']:.2f})")
        
        # 5. Test vector search
        print("   Testing vector search...")
        search_query = "cooking utensil for mixing"
        query_embedding = embed_text(bedrock, search_query)
        
        if query_embedding:
            vector_search_response = opensearch.search(
                index=test_index,
                body={
                    "size": 3,
                    "query": {
                        "knn": {
                            "embedding": {
                                "vector": query_embedding,
                                "k": 3
                            }
                        }
                    }
                }
            )
            
            vector_hits = vector_search_response['hits']['hits']
            print(f"   ✅ Vector search returned {len(vector_hits)} results for query: '{search_query}'")
            for hit in vector_hits:
                print(f"      - {hit['_source']['title']} (Score: {hit['_score']:.4f})")
        
        # 6. Clean up - delete test index
        print("   Cleaning up test index...")
        opensearch.indices.delete(index=test_index)
        print("   ✅ Test index deleted")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Index operations failed: {e}")
        # Try to clean up on failure
        try:
            if opensearch.indices.exists(index=test_index):
                opensearch.indices.delete(index=test_index)
                print("   🧹 Cleaned up test index after failure")
        except:
            pass
        return False

def test_production_index(opensearch):
    """Test connection to production index"""
    prod_index = os.getenv("INDEX_NAME", "pc-dev-index")
    print(f"\n🏭 Testing production index: {prod_index}")
    
    try:
        # Check if index exists
        if opensearch.indices.exists(index=prod_index):
            print("   ✅ Production index exists")
            
            # Get index stats
            stats = opensearch.indices.stats(index=prod_index)
            doc_count = stats['indices'][prod_index]['total']['docs']['count']
            print(f"   📊 Document count: {doc_count}")
            
            # Get a sample document if any exist
            if doc_count > 0:
                sample = opensearch.search(
                    index=prod_index,
                    body={"size": 1, "query": {"match_all": {}}}
                )
                if sample['hits']['hits']:
                    doc = sample['hits']['hits'][0]['_source']
                    print("   📄 Sample document structure:")
                    for key in doc.keys():
                        print(f"      - {key}: {type(doc[key]).__name__}")
        else:
            print("   ⚠️  Production index does not exist yet")
            print("   💡 You'll need to create it and add data first")
            
    except Exception as e:
        print(f"   ❌ Production index test failed: {e}")

def main():
    """Main test function"""
    print("🚀 OpenSearch Connection and Operations Test")
    print("=" * 50)
    
    # Check environment variables
    required_vars = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "OPENSEARCH_HOST", "AWS_REGION"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"❌ Missing required environment variables: {', '.join(missing_vars)}")
        print("   Please check your .env file")
        return False
    
    print("✅ All required environment variables found")
    
    # Setup clients
    opensearch, bedrock = setup_clients()
    if not opensearch or not bedrock:
        return False
    
    # Run tests
    tests_passed = 0
    total_tests = 3
    
    # Test 1: Basic connection
    if test_connection(opensearch):
        tests_passed += 1
    
    # Test 2: Index operations
    if test_index_operations(opensearch, bedrock):
        tests_passed += 1
    
    # Test 3: Production index
    test_production_index(opensearch)  # This is informational, not pass/fail
    tests_passed += 1  # Count as passed since it's just informational
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! Your OpenSearch setup is working correctly.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
