import os

# google-genai 3 defaults to v1, which drops preview and -latest models. live sets its own version
os.environ.setdefault("GOOGLE_GENAI_API_VERSION", "v1beta")
