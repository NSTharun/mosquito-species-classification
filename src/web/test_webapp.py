import requests
import os
import time

URL = "http://127.0.0.1:5000/predict"
TEST_FILE = "data/raw/Aedes_aegypti/Aedes_aegypti_000.wav"

def test_app():
    if not os.path.exists(TEST_FILE):
        print(f"Test file {TEST_FILE} not found!")
        return

    print(f"Testing {URL} with {TEST_FILE}...")
    
    with open(TEST_FILE, 'rb') as f:
        files = {'file': f}
        try:
            response = requests.post(URL, files=files)
            print(f"Status Code: {response.status_code}")
            print(f"Response: {response.json()}")
            
            if response.status_code == 200 and 'species' in response.json():
                print("SUCCESS: Web app is working correctly!")
            else:
                print("FAILURE: Unexpected response.")
                
        except requests.exceptions.ConnectionError:
            print("FAILURE: Could not connect to the app. Is it running?")

if __name__ == "__main__":
    # Give the server a moment to start if running via subprocess (not applicable here as we assume it's running in bg)
    test_app()
