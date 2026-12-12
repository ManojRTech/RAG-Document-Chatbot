
import os
import sys
import hashlib
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ---------------- CONFIGURATION ----------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found!")

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 150
TOP_K = 3


# ---------------- VECTOR DATABASE ----------------

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="document_collection",
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)


# ---------------- DOCUMENT PROCESSING ----------------

def read_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    if not content.strip():
        raise ValueError("The document is empty!")

    return content


def split_text(text, chunk_size):

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks


# ---------------- EMBEDDINGS ----------------

def generate_embeddings(texts, task_type):

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        embedding.values
        for embedding in result.embeddings
    ]


# ---------------- DOCUMENT INGESTION ----------------

def ingest_document(file_path):

    print("\nReading document...")

    content = read_file(file_path)

    chunks = split_text(content, CHUNK_SIZE)

    print(f"Total chunks: {len(chunks)}")

    print("Generating document embeddings...")

    embeddings = generate_embeddings(
        chunks,
        "RETRIEVAL_DOCUMENT"
    )

    # Create stable IDs based on document content
    file_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    ids = [
        f"{file_hash}-{i}"
        for i in range(len(chunks))
    ]

    # Remove the previous version of this source
    source = str(Path(file_path).resolve())

    collection.delete(
        where={"source": source}
    )

    # Store chunks and their embeddings
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {
                "source": source,
                "chunk_index": i
            }
            for i in range(len(chunks))
        ]
    )

    print("Document successfully indexed!")
    print(f"Stored chunks: {len(chunks)}")


# ---------------- RETRIEVAL ----------------

def retrieve_relevant_chunks(question):

    print("\nSearching relevant information...")

    query_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count())
    )

    retrieved_documents = results["documents"][0]

    return retrieved_documents


# ---------------- GENERATION ----------------

def generate_answer(question, context_chunks):

    context = "\n\n".join(context_chunks)

    prompt = f"""
    You are an assistant that answers questions using
    the provided document context.

    Rules:
    - Answer using only the provided context.
    - Do not invent information.
    - If the answer is not available in the context,
      clearly say that the document does not contain
      enough information.

    Document context:
    {context}

    User question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response!")

    return response.text


# ---------------- RAG PIPELINE ----------------

def answer_question(question):

    context_chunks = retrieve_relevant_chunks(question)

    if not context_chunks:
        return "No relevant information found."

    answer = generate_answer(
        question,
        context_chunks
    )

    return answer


# ---------------- MAIN APPLICATION ----------------

def main():

    if len(sys.argv) < 2:
        print("Usage: python main.py <document.txt>")
        return

    file_path = sys.argv[1]

    try:
        ingest_document(file_path)

        print("\nDocument chatbot is ready!")
        print("Type 'exit' to quit.\n")

        while True:

            question = input("You: ").strip()

            if question.lower() == "exit":
                print("Goodbye!")
                break

            if not question:
                continue

            answer = answer_question(question)

            print(f"\nAI: {answer}\n")

    except FileNotFoundError:
        print("File does not exist!")

    except Exception as e:
        print(f"Application error: {e}")


if __name__ == "__main__":
    main()
