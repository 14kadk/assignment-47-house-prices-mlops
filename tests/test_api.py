
import json
from pathlib import Path

import pandas as pd
import requests


ROOT_DIR = Path(__file__).resolve().parents[1]

API_URL = "http://localhost:8000"
TEST_DATA_PATH = ROOT_DIR / "data" / "test.csv"


def main():
    test_data = pd.read_csv(TEST_DATA_PATH)

    sample = test_data.drop(columns=["Id"]).iloc[0]

    payload = {
        "features": json.loads(sample.to_json())
    }

    print("Sending prediction request...")
    print("Waiting for model inference...")

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=120,
        )

        print(f"HTTP Status: {response.status_code}")
        print("Response:")
        print(json.dumps(response.json(), indent=4))

        response.raise_for_status()

    except requests.exceptions.Timeout:
        print("Request timed out after 120 seconds.")
        raise

    except requests.exceptions.RequestException as error:
        print(f"Request failed: {error}")
        raise


if __name__ == "__main__":
    main()
