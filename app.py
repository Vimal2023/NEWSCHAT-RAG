import os
from sentence_transformers import SentenceTransformer
import chromadb

# Initialize local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight, fast

# Initialize ChromaDB client with persistence
chroma_client = chromadb.PersistentClient(path="chroma_persistent_storage")
collection_name = "document_qa_collection"
collection = chroma_client.get_or_create_collection(name=collection_name)

# Function to load documents from a directory
def load_documents_from_directory(directory_path):
    print("==== Loading documents from directory ====")
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(os.path.join(directory_path, filename), "r", encoding="utf-8") as file:
                documents.append({"id": filename, "text": file.read()})
    return documents

# Function to split text into chunks
def split_text(text, chunk_size=1000, chunk_overlap=20):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks

# Function to generate local embeddings
def local_embedding_func(texts):
    if isinstance(texts, str):
        return model.encode(texts).tolist()
    else:
        return [emb.tolist() for emb in model.encode(texts)]

# Load and split documents
directory_path = "./news_articles"
documents = load_documents_from_directory(directory_path)
print(f"Loaded {len(documents)} documents")

chunked_documents = []
for doc in documents:
    chunks = split_text(doc["text"])
    print(f"==== Splitting {doc['id']} into {len(chunks)} chunks ====")
    for i, chunk in enumerate(chunks):
        chunked_documents.append({"id": f"{doc['id']}_chunk{i+1}", "text": chunk})

# Upsert documents with embeddings into ChromaDB
for doc in chunked_documents:
    embedding = local_embedding_func(doc["text"])
    print(f"==== Inserting chunk {doc['id']} into DB ====")
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
        embeddings=[embedding]
    )

# Function to query documents
def query_documents(question, n_results=2):
    # Generate embedding for the query
    query_embedding = local_embedding_func(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    print("==== Returning relevant chunks ====")
    return relevant_chunks

# Example usage
question = "tell me about databricks"
relevant_chunks = query_documents(question)
print("==== Retrieved chunks ====")
for chunk in relevant_chunks:
    print("-", chunk)
