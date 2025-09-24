#!/usr/bin/env python3
"""
Simple script to test the API
Run this AFTER starting the server with: python run.py
"""

import requests
import json
import sys

def test_api():
    print("🧪 Testing RAG API...")
    print("=" * 40)
    
    # Test query
    query = "What kitchen tools do you recommend?"
    
    try:
        # Make API request
        response = requests.post(
            "http://localhost:8000/ask",
            json={"query": query},
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print(f"✅ API is working!")
            print(f"Query: {result['query']}")
            print(f"Found {len(result['context'])} products")
            print(f"Response: {str(result['answer'])[:200]}...")
            
        else:
            print(f"❌ API Error: {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API")
        print("Make sure the server is running with: python run.py")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api()
