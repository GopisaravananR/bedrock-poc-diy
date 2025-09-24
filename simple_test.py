#!/usr/bin/env python3
"""
Simple OpenSearch Test Script
Tests basic connectivity with existing packages
"""

import os, json, sys
from dotenv import load_dotenv
import boto3

# Load environment variables
load_dotenv()

def test_bedrock_embedding():
    """Test Bedrock embedding generation"""
    print("🔍 Testing Bedrock embedding generation...")
    try:
        bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))
        
        test_text = "This is a test for embedding generation"
        response = bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps({"inputText": test_text})
        )
        
        result = json.loads(response["body"].read())
        embedding = result["embedding"]
        
        print(f"✅ Embedding generated successfully!")
        print(f"   - Text: '{test_text}'")
        print(f"   - Embedding dimension: {len(embedding)}")
        print(f"   - First 5 values: {embedding[:5]}")
        return True
        
    except Exception as e:
        print(f"❌ Bedrock embedding test failed: {e}")
        return False

def test_bedrock_generation():
    """Test Bedrock text generation"""
    print("\n🔍 Testing Bedrock text generation...")
    try:
        bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))
        
        prompt = "What is the capital of France? Answer in one sentence."
        
        # Note: Different models have different input formats
        # Use Claude 3.5 Sonnet format
        response = bedrock.invoke_model(
            modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
            contentType="application/json",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 100,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            })
        )
        
        result = json.loads(response["body"].read())
        generated_text = result.get("content", [{}])[0].get("text", "No text generated")
        
        print(f"✅ Text generation successful!")
        print(f"   - Prompt: '{prompt}'")
        print(f"   - Response: '{generated_text.strip()}'")
        return True
        
    except Exception as e:
        print(f"❌ Bedrock generation test failed: {e}")
        return False

def check_environment():
    """Check required environment variables"""
    print("🔍 Checking environment variables...")
    
    required_vars = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY", 
        "AWS_REGION",
        "OPENSEARCH_HOST",
        "INDEX_NAME"
    ]
    
    missing = []
    for var in required_vars:
        value = os.getenv(var)
        if not value:
            missing.append(var)
        else:
            # Mask sensitive values
            if "KEY" in var or "SECRET" in var:
                display_value = f"{value[:4]}***{value[-4:]}" if len(value) > 8 else "***"
            else:
                display_value = value
            print(f"   ✅ {var}: {display_value}")
    
    if missing:
        print(f"   ❌ Missing variables: {', '.join(missing)}")
        return False
    
    print("   ✅ All required environment variables found!")
    return True

def analyze_opensearch_config():
    """Analyze OpenSearch configuration"""
    print("\n🔍 Analyzing OpenSearch configuration...")
    
    opensearch_host = os.getenv("OPENSEARCH_HOST")
    if not opensearch_host:
        print("   ❌ OPENSEARCH_HOST not set")
        return
    
    print(f"   🔗 Hostname: {opensearch_host}")
    
    # Determine service type
    if ".aoss." in opensearch_host:
        print("   🏷️  Type: Amazon OpenSearch Serverless (AOSS)")
        print("   ⚠️  Note: Serverless requires special authentication")
    elif ".es.amazonaws.com" in opensearch_host:
        print("   🏷️  Type: Amazon OpenSearch Service (Managed)")
    else:
        print("   🏷️  Type: Self-managed or other")
    
    # Extract region from hostname if possible
    parts = opensearch_host.split(".")
    for part in parts:
        if part.startswith("us-") or part.startswith("eu-") or part.startswith("ap-"):
            print(f"   🌍 Detected region from hostname: {part}")
            configured_region = os.getenv("AWS_REGION")
            if part != configured_region:
                print(f"   ⚠️  Region mismatch: hostname suggests {part}, configured: {configured_region}")
            break

def main():
    """Main test function"""
    print("🚀 Simple AWS Services Test")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 3
    
    # Test 1: Environment check
    if check_environment():
        tests_passed += 1
    
    # Test 2: Bedrock embedding
    if test_bedrock_embedding():
        tests_passed += 1
    
    # Test 3: Bedrock generation  
    if test_bedrock_generation():
        tests_passed += 1
    
    # Analysis (not counted as test)
    analyze_opensearch_config()
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 AWS services are working correctly!")
        print("📝 Next step: Fix OpenSearch connectivity")
    else:
        print("⚠️  Some AWS services failed. Check configuration.")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
