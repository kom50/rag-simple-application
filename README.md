# 📘 **RAG-PDF Chatbot (Python)**

A fully interactive **RAG (Retrieval-Augmented Generation)** chatbot built in Python using:

* **VoyageAI** for high-quality embeddings
* **Groq LLMs** (Llama 3.1 models) for fast inference
* **Streaming answers** (ChatGPT-style token streaming)
* **Conversation memory** (persistent chat context)
* **PDF ingestion + vector search**
* **Colorful terminal chat UI**

This tool lets you **chat with a PDF** in real time.

![alt text](<screenshort.png>)

---

## ✨ Features

### ✔️ **PDF → Vector Store**

* Extracts text from a PDF
* Splits into chunks
* Generates embeddings using VoyageAI
* Saves into a JSON vector store

---

### ✔️ **RAG Search**

* Performs semantic search on stored embeddings
* Retrieves top-k relevant chunks
* Sends them to the LLM as context

---

### ✔️ **Streaming LLM Responses**

* Real-time streaming output
* Claude-style message formatting
* Text appears token by token with cyan color

---

### ✔️ **Conversation Memory**

* Remembers previous Q/A
* Future questions become contextual
* Chat behaves like ChatGPT but grounded in your PDF

---

### ✔️ **Interactive CLI**

* Chat with your PDF inside the terminal
* Color-coded interface for better readability

---

## 📦 Installation

### **1. Clone the repo**

```bash
git clone https://github.com/yourname/rag-python
cd rag-python
```

### **2. Create a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### **3. Install dependencies**

```bash
pip install -r requirements.txt
```

### **4. Create your `.env` file**

Create a file named `.env`:

```bash
VOYAGE_API_KEY=your_voyage_key
GROQ_API_KEY=your_groq_key
```

---

## 🚀 Usage

### **1. Build the vector store**

Place your PDF inside `./pdf/docs.pdf`.

Then run:

```bash
python rag.py build
```

This will:

✔ Read PDF
✔ Split into chunks
✔ Generate embeddings
✔ Save vector store to `./data/vectors.json`

---

### **2. Ask a single question**

```bash
python rag.py ask "What is this document about?"
```

---

### **3. Interactive Chat Mode (recommended)**

```bash
python rag.py create
```

Example:

```
🔁 Interactive RAG Chat Mode
Streaming enabled + conversation memory activated.

❓ You: What is the purpose of the document?

Assistant:
...streaming tokens...
```

---

## 📂 Project Structure

```
rag-python/
│
├── rag.py              # Main RAG chatbot script
├── pdf/docs.pdf        # Your PDF file
├── data/vectors.json   # Auto-generated vector store
├── .env                # API keys
└── requirements.txt
```

---

## 🔍 How It Works (Architecture)

1. **PDF → Text** using PyPDF2
2. **Text → Chunks** (500 words each)
3. **Chunks → Embeddings** using VoyageAI
4. **Query → Embedding**
5. **Semantic similarity search** (cosine similarity)
6. **Top chunks → LLM (Groq)**
7. **LLM answers only from the PDF context**
8. **Streaming output returned token-by-token**
9. **Conversation history included in every request**

---

## 🧠 Conversation Memory Format

Your chat history is stored as:

```python
chat_history = [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
]
```

This is appended automatically after every question.

---

## 📜 Example Output (Demo)

```
❓ You: Summarize chapter 2

Assistant:
Chapter 2 discusses the architecture of the system...
```

Tokens flow like:

```
C
ha
pt
er
...
```

---

## 🛠 Requirements

* Python 3.10+
* VoyageAI account + API key
* Groq account + API key

---

## 🔮 Future Enhancements (optional)

If you want, I can add:

* Multi-PDF support
* Local vector DB (ChromaDB / LanceDB)
* Auto-summaries of long chat history
* Markdown rendering
* Web UI (FastAPI + React)

Just tell me: **“Add multi PDF support”** or **“Add web UI”**.

---

## ⭐ If you like this project…

You can star the GitHub repo and share it with others who want **ChatGPT for PDFs**.

--- 