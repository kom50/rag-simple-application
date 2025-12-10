import json
import numpy as np
import PyPDF2
import sys
import os
from voyageai import Client as VoyageClient
from groq import Groq
from dotenv import load_dotenv

# Load .env
load_dotenv()

# Initialize clients
voyage = VoyageClient(api_key=os.getenv("VOYAGE_API_KEY"))
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

STORE_PATH = "./data/vectors.json"


# ---- PDF Text Extraction ----
def load_pdf_text(path):
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text


# ---- Chunk Text ----
def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]


# ---- Embeddings ----
def embed(text):
    res = voyage.embed(model="voyage-2", texts=[text])
    return res.embeddings[0]


# ---- Cosine Similarity ----
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---- Build Vector Store ----
def build_store(pdf_path):
    print("📄 Reading PDF...")
    text = load_pdf_text(pdf_path)

    print("✂️ Chunking...")
    chunks = chunk_text(text)

    vectors = []
    print("🧠 Embedding chunks...")

    for chunk in chunks:
        vectors.append({
            "chunk": chunk,
            "embedding": embed(chunk)
        })

    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    with open(STORE_PATH, "w") as f:
        json.dump(vectors, f, indent=2)

    print("✅ Vector store created!")


# ---- Semantic Search ----
def search(query, top_k=3):
    with open(STORE_PATH) as f:
        vectors = json.load(f)

    query_emb = embed(query)
    scored = []

    for item in vectors:
        score = cosine_similarity(query_emb, item["embedding"])
        scored.append((score, item["chunk"]))

    scored.sort(reverse=True, key=lambda x: x[0])
    return "\n\n".join(chunk for _, chunk in scored[:top_k])


# ---- Ask Question ----
def ask(query):
    context = search(query)
    prompt = f"""
Use ONLY the following PDF context to answer the question.

Context:
{context}

Question: {query}
"""
    res = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n💡 Answer:")
    print(res.choices[0].message.content)


# ---- Interactive Terminal Loop ----
def interactive_mode():
    print("\n🔁 Interactive RAG Mode")
    print("Type your question below.")
    print("Type 'exit', 'quit', or 'q' to stop.\n")

    while True:
        query = input("❓ Ask: ").strip()
        if query.lower() in ["exit", "quit", "q"]:
            print("👋 Exiting. Goodbye!")
            break
        if not query:
            continue
        ask(query)
        print("\n" + "-" * 50 + "\n")


# ---- CLI Commands ----
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python rag.py build       # Build vector store from PDF")
        print("  python rag.py ask QUERY   # Ask a single question")
        print("  python rag.py create      # Interactive terminal mode")
        exit()

    command = sys.argv[1]

    if command == "build":
        build_store("./pdf/docs.pdf")
    elif command == "ask":
        question = " ".join(sys.argv[2:])
        ask(question)
    elif command == "create":
        interactive_mode()
    else:
        print("❌ Unknown command")
