import os
from dotenv import load_dotenv
from google import genai  # Correct import for the new SDK

# Load environment variables from .env file
load_dotenv()

# Initialize the Client
# The SDK automatically handles the versioning based on the model/method used
client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

print(f"Listing models for API version: {os.getenv('GOOGLE_API_VERSION', 'v1')}")

try:
    # Use client.models.list() for the new SDK
    for model in client.models.list():
        # Check if 'embedContent' is in the supported methods for embedding models
        if "embedding" in model.name:
            print(f"  {model.name}")
            # In the new SDK, supported methods are in model.supported_methods
            print(f"    Supported methods: {model.supported_methods}")
            
except Exception as e:
    print(f"Error listing models: {e}")
