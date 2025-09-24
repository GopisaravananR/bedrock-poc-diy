#!/usr/bin/env python3
"""
Test script for streaming endpoints
"""

import requests
import json
import sys

def test_ask_stream():
    """Test the /ask streaming endpoint"""
    print("🧪 Testing /ask streaming endpoint...")
    print("=" * 50)
    
    query = "What kitchen tools do you recommend?"
    
    try:
        response = requests.post(
            "http://localhost:8000/ask",
            json={"query": query},
            stream=True,
            headers={"Accept": "text/event-stream"}
        )
        
        if response.status_code == 200:
            print(f"Query: {query}")
            print()
            
            current_response = ""
            
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        try:
                            data = json.loads(line_str[6:])
                            
                            if data.get('type') == 'status':
                                print(f"📊 Status: {data.get('message')}")
                            elif data.get('type') == 'context':
                                print(f"🔍 Found {data.get('products_found')} products")
                            elif data.get('type') == 'answer_start':
                                print("🤖 AI Response: ", end="", flush=True)
                            elif data.get('type') == 'token':
                                content = data.get('content', '')
                                print(content, end="", flush=True)
                                current_response += content
                            elif data.get('type') == 'done':
                                print("\n✅ Stream completed!")
                                break
                            elif data.get('type') == 'error':
                                print(f"\n❌ Error: {data.get('message')}")
                                break
                                
                        except json.JSONDecodeError:
                            # Skip non-JSON lines
                            pass
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            print(f"Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    """Run the test"""
    print("🚀 Testing RAG Streaming Endpoint")
    print("Make sure your server is running with: python run.py")
    print()
    
    # Test the streaming endpoint
    test_ask_stream()
    
    print("\n" + "=" * 50)
    print("✅ Test completed!")
    print("\nTo test manually:")
    print("1. Open test_streaming.html in your browser")
    print("2. Or use curl:")
    print("   curl -N -X POST http://localhost:8000/ask \\")
    print("        -H 'Content-Type: application/json' \\")
    print("        -d '{\"query\":\"What kitchen tools do you recommend?\"}'")

if __name__ == "__main__":
    main()
