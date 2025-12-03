"""Test script with better queries for the normal distribution PDF."""
import requests
import json

API_URL = "http://localhost:8000/api/chat"

def test_query(question):
    """Send a test query to the API."""
    print(f"\n{'='*80}")
    print(f"QUESTION: {question}")
    print('='*80)
    
    response = requests.post(
        API_URL,
        json={"message": question, "conversation_id": "test-456"}
    )
    
    if response.status_code == 200:
        data = response.json()
        print(f"\nANSWER:\n{data['response']}")
    else:
        print(f"ERROR: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    # Test queries about the normal distribution PDF
    test_query("What is the 68-95-99.7 rule?")
    test_query("Explain the properties of a normal distribution")
    test_query("What is the empirical rule?")
    test_query("Tell me about the bell curve")
