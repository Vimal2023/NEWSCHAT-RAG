# NEWSCHAT-RAG

## Overview
NEWSCHAT RAG is a **news articles chatbot** that provides instant answers using a **Naive RAG (Retrieval-Augmented Generation)** approach.  
It splits documents into chunks, generates embeddings using **local Sentence-Transformers**, stores them in **ChromaDB**, and retrieves relevant chunks to answer user queries.

## Features
- Query any news article instantly
- Local embeddings (OpenAI-free)
- Persistent storage with ChromaDB
- Naive RAG pipeline: Retrieve → Generate
- Concise answers (3 sentences max)

## Tech Stack
- Python
- [Sentence-Transformers](https://www.sbert.net/)
- [ChromaDB](https://www.trychroma.com/)
- Optional: OpenAI GPT for answer generation

## Usage
1. Place your `.txt` news articles inside `news_articles/` folder
2. Run the app:
   ```bash
   python app.py
   ```
3. Example query:
   ```bash
   question = "tell me about databricks"
   relevant_chunks = query_documents(question)
   print(relevant_chunks)
   ```

## Project Workflow

1. Load news articles from directory
2. Split each document into chunks
3. Generate embeddings using Sentence-Transformers
4. Store embeddings and chunks in ChromaDB
5. Query ChromaDB using user questions
6. Retrieve relevant chunks and generate concise answers

## Future Improvements

- Add more news sources dynamically
- Integrate a front-end chat interface
- Replace Naive RAG with advanced RAG pipelines

