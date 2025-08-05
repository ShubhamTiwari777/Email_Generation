
"""
Test script for the Email Assistant API
"""
import requests
import json

# API base URL
BASE_URL = "http://0.0.0.0:5000"

def test_api():
    """Test the FastAPI endpoints"""
    
    # Test data
    test_email = """
    Subject: Meeting Follow-up
    
    Hi John,
    
    Thank you for the productive meeting yesterday. I wanted to follow up on the action items we discussed:
    
    1. Review the project timeline
    2. Get feedback from the design team
    3. Schedule a follow-up meeting next week
    
    Could you please confirm your availability for next Tuesday at 2 PM?
    
    Best regards,
    Sarah
    """
    
    print("🧪 Testing Email Assistant API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 2: Get status
    print("\n2. Testing status endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/status")
        print(f"Status: {response.status_code}")
        data = response.json()
        print(f"AI Available: {data['is_ai_available']}")
        print(f"Summarization Available: {data['is_summarization_available']}")
        print(f"Sentiment Available: {data['is_sentiment_available']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 3: Generate reply
    print("\n3. Testing reply generation...")
    try:
        payload = {
            "email_content": test_email,
            "force_template": False
        }
        response = requests.post(f"{BASE_URL}/generate-reply", json=payload)
        print(f"Status: {response.status_code}")
        data = response.json()
        if data['success']:
            print(f"Reply generated using: {data['mode_used']}")
            print(f"Reply preview: {data['reply'][:100]}...")
        else:
            print(f"Error: {data['error']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 4: Generate summary
    print("\n4. Testing email summarization...")
    try:
        payload = {
            "email_content": test_email,
            "summary_type": "stuff"
        }
        response = requests.post(f"{BASE_URL}/summarize", json=payload)
        print(f"Status: {response.status_code}")
        data = response.json()
        if data['success']:
            print(f"Summary: {data['summary']}")
        else:
            print(f"Error: {data['error']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test 5: Analyze sentiment
    print("\n5. Testing sentiment analysis...")
    try:
        payload = {
            "email_content": test_email,
            "analysis_type": "combined"
        }
        response = requests.post(f"{BASE_URL}/analyze-sentiment", json=payload)
        print(f"Status: {response.status_code}")
        data = response.json()
        if data['success']:
            analysis = data['analysis']
            print(f"Sentiment: {analysis.get('final_sentiment', 'N/A')}")
            print(f"Confidence: {analysis.get('confidence_score', 0):.2f}")
            print(f"Method: {analysis.get('analysis_method', 'N/A')}")
        else:
            print(f"Error: {data['error']}")
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API testing completed!")

if __name__ == "__main__":
    test_api()
