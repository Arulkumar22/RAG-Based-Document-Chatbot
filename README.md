
# RAG-Based Document Chatbot

A document question-answering application built with
**Retrieval-Augmented Generation (RAG)**. Upload PDF, TXT, or Markdown
files and ask questions about their content. The application retrieves
relevant document chunks and uses a locally running LLM to generate
grounded answers with source citations.

## Features

-   Upload PDF, TXT, and Markdown documents.
-   Extract and split document text into chunks.
-   Generate embeddings locally using a Hugging Face
    sentence-transformer model.
-   Store and search embeddings in a persistent local ChromaDB
    collection.
-   Retrieve relevant chunks using semantic similarity search.
-   Rerank retrieved chunks with a Hugging Face cross-encoder.
-   Generate answers using Ollama and Llama 3.2.
-   Display source filenames and page citations when available.
-   Delete indexed documents.
-   No Pinecone or Groq API key is required.

> Ollama and the embedding/reranking models run locally after
> installation and model downloads. Internet access is needed initially
> to install dependencies and download models. ChromaDB stores vectors
> on the local machine.

## Technology Stack

  Component         Technology
 
  Backend           Python, FastAPI
  Frontend          HTML, CSS, JavaScript
  RAG framework     LangChain
  Vector database   ChromaDB
  Embeddings        Hugging Face sentence-transformers
  LLM               Ollama -- Llama 3.2
  Reranking         Hugging Face Cross-Encoder

## How RAG Works

### Document ingestion

1.  The user uploads a PDF, TXT, or Markdown file.
2.  The document loader extracts its text.
3.  The text splitter divides the content into overlapping chunks.
4.  The embedding model converts each chunk into a vector.
5.  ChromaDB stores the vectors, text, and metadata locally.

### Question answering

1.  The user submits a question.
2.  The embedding model converts the question into a vector.
3.  ChromaDB retrieves semantically relevant document chunks.
4.  The cross-encoder reranks the retrieved chunks.
5.  The selected chunks are supplied as context to Llama 3.2 through
    Ollama.
6.  The model generates an answer grounded in the retrieved context.
7.  The application returns the answer and available source citations.

## Project Structure

``` text
RAG-Based-Document-Chatbot/
├── app.py                 # FastAPI application and API endpoints
├── config.py              # Application configuration
├── models.py              # Request and response models
├── rag_service.py         # Document ingestion, retrieval, and answering
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment configuration
├── .gitignore             # Files excluded from Git
├── uploads/               # Temporary uploaded files (not committed)
├── chroma_db/              # Persistent local ChromaDB data (not committed)
├── static/
│   ├── app.js
│   └── style.css
└── templates/
    └── index.html
```

The exact files may vary slightly depending on your project version.

## Prerequisites

-   Python version supported by the packages in `requirements.txt`
    (Python 3.10+ is a reasonable starting point).
-   Git.
-   Ollama installed.
-   Llama 3.2 downloaded through Ollama.

## Installation and Setup

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR_USERNAME/RAG-Based-Document-Chatbot.git
cd RAG-Based-Document-Chatbot
```

### 2. Create and activate an environment

Using Conda:

``` bash
conda create -n rag-chatbot python=3.11
conda activate rag-chatbot
```

Or using Python's virtual environment:

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and prepare Ollama

Download Ollama: https://ollama.com/download

Pull the model:

``` bash
ollama pull llama3.2
```

Ensure the Ollama service is running. Check downloaded models with:

``` bash
ollama list
```

### 5. Configure environment variables

If your application uses environment variables, create a local `.env`
file based on `.env.example`.

For example, if these settings are supported by your `config.py`:

``` env
OLLAMA_MODEL=llama3.2
```

Only include variables that your actual application configuration reads.
Do not commit `.env`, passwords, or API keys. This project is intended
to run without Pinecone or Groq credentials; verify that old cloud API
settings are no longer required by your code.

### 6. Run the application

``` bash
python app.py
```

Open:

http://127.0.0.1:8000

If your project uses a different startup command, follow the command
configured in `app.py`.

## How to Use

1.  Open the chatbot in your browser.
2.  Select a PDF, TXT, or Markdown document.
3.  Upload and index the document.
4.  Wait for ingestion to finish.
5.  Enter a question about the uploaded document.
6.  Read the generated answer and source citations.

## Important Notes

-   ChromaDB data is stored locally and should be excluded from Git. It
    is created on the machine when documents are indexed.
-   Uploaded documents should be excluded from Git to avoid publishing
    private or copyrighted material.
-   The first model download may take time and requires an internet
    connection.
-   Answers depend on the quality of the uploaded documents and
    retrieved chunks.
-   This is a learning/demo application, not a production security
    system. Anyone who can access the application may be able to query
    the shared knowledge base. Add authentication and authorization
    before exposing it to other users.

## Future Improvements

-   Add chat history and conversation memory.
-   Support more document formats.
-   Add streaming responses.
-   Improve document management and deletion.
-   Add authentication for multi-user deployments.
-   Add Docker support.

## Learning Outcomes

This project demonstrates practical understanding of:

-   Retrieval-Augmented Generation (RAG).
-   Document loading and text chunking.
-   Embedding generation.
-   Vector databases and semantic search.
-   Similarity retrieval and reranking.
-   Local LLM integration using Ollama.
-   Building APIs with FastAPI.
-   Connecting a frontend to a Python backend.

## Author

**Your Name**

GitHub: [Arulkumar22](https://github.com/Arulkumar22)



If you find this project useful, feel free to star the repository.

# RAG-Based-Document-Chatbot
A local Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions using ChromaDB, LangChain, and Ollama.

