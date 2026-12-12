import os
import sys
import hashlib
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# =============== CONFIGURATION ===============

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 150
TOP_K = 3


# =============== VECTOR DATABASE ===============

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents",
    configuration={"hnsw": {"space": "cosine"}}
)


# =============== FILE PROCESSING ===============

def read_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    if not content.strip():
        raise ValueError("The document is empty!")

    return content


def split_text(text):

    words = text.split()
    chunks = []

    for i in range(0, len(words), CHUNK_SIZE):
        chunk = words[i:i + CHUNK_SIZE]
        chunks.append(" ".join(chunk))

    return chunks


# =============== EMBEDDINGS ===============

def generate_embeddings(texts, task_type):

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return [
        item.values
        for item in result.embeddings
    ]


# =============== DOCUMENT INGESTION ===============

def ingest_document(file_path):

    print("\nReading document...")

    content = read_file(file_path)
    chunks = split_text(content)

    source = str(Path(file_path).resolve())

    file_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    source_id = hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()[:12]

    # Check whether this document is already indexed
    existing = collection.get(
        where={"source": source},
        include=["metadatas"]
    )

    existing_metadata = existing["metadatas"]

    if existing_metadata and all(
        item.get("file_hash") == file_hash
        for item in existing_metadata
    ):
        print("Document is already indexed.")
        print("Using previously stored embeddings.")
        return

    # Remove the older version if the document changed
    if existing["ids"]:
        collection.delete(
            where={"source": source}
        )

    print(f"Total chunks: {len(chunks)}")
    print("Generating embeddings...")

    embeddings = generate_embeddings(
        chunks,
        "RETRIEVAL_DOCUMENT"
    )

    ids = [
        f"{source_id}-{file_hash[:12]}-{i}"
        for i in range(len(chunks))
    ]

    metadata = [
        {
            "source": source,
            "file_hash": file_hash,
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )

    print("Document successfully indexed!")
    print(f"Stored chunks: {len(chunks)}")


# =============== RETRIEVAL ===============

def retrieve_relevant_chunks(question):

    if collection.count() == 0:
        return []

    query_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count())
    )

    return results["documents"][0] or []


# =============== GENERATION ===============

def generate_answer(question, context_chunks):

    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using only the context below.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge to fill missing information.
3. If the answer is not present in the context,
   clearly say that the document does not contain
   enough information.
4. Give a clear and concise answer.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response!")

    return response.text


# =============== RAG PIPELINE ===============

def answer_question(question):

    print("\nRetrieving relevant information...")

    context_chunks = retrieve_relevant_chunks(question)

    if not context_chunks:
        return "No relevant document information found."

    return generate_answer(
        question,
        context_chunks
    )


# =============== MAIN APPLICATION ===============

def main():

    if len(sys.argv) != 2:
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
