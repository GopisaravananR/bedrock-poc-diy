#!/usr/bin/env python3
"""
Simple script to test the API
Run this AFTER starting the server with: python run.py
"""

import requests
import json
import sys

def test_api():
    print("🧪 Testing RAG Streaming API...")
    print("=" * 40)
    
    # Test query
    query = "What kitchen tools do you recommend?"
    
    try:
        # Make streaming API request
        response = requests.post(
            "http://localhost:8000/ask",
            json={"query": query},
            headers={"Accept": "text/event-stream"},
            stream=True,
            timeout=30
        )
        
        if response.status_code == 200:
            print(f"✅ Streaming API is working!")
            print(f"Query: {query}")
            print("📡 Streaming response:")
            print("-" * 30)
            
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        try:
                            data = json.loads(line_str[6:])
                            if data.get('type') == 'status':
                                print(f"Status: {data.get('message')}")
                            elif data.get('type') == 'context':
                                print(f"Found {data.get('products_found')} products")
                            elif data.get('type') == 'answer_start':
                                print("AI Response: ", end="", flush=True)
                            elif data.get('type') == 'token':
                                print(data.get('content', ''), end="", flush=True)
                            elif data.get('type') == 'done':
                                print("\n✅ Stream completed!")
                                break
                            elif data.get('type') == 'error':
                                print(f"\n❌ Error: {data.get('message')}")
                                break
                        except json.JSONDecodeError:
                            pass
            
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
