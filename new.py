import os

# Check for the specific variable
api_version = os.environ.get('GOOGLE_API_VERSION', 'Variable not found')

print(f"GOOGLE_API_VERSION is currently: {api_version}")

if api_version == 'v1beta':
    print("Warning: Your version is set to v1beta, which might cause 404 errors for newer models.")
