
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found!")

client = genai.Client(api_key=api_key)

text = "How do I recover a failed data pipeline?"

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=text
)

embedding = result.embeddings[0].values

print("Embedding length:", len(embedding))
print("First 10 values:", embedding[:10])
