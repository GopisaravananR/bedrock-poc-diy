#!/usr/bin/env python3
"""
Simple script to run the RAG application
Just run: python run.py
"""

import uvicorn
import sys
import os

def main():
    print("🚀 Starting RAG Application...")
    print("=" * 50)
    print("API will be available at:")
    print("  http://localhost:8000")
    print("  http://localhost:8000/docs (Swagger UI)")
    print("=" * 50)
    print("Press Ctrl+C to stop the server")
    print()
    
    try:
        # Run the FastAPI app
        uvicorn.run(
            "app:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
