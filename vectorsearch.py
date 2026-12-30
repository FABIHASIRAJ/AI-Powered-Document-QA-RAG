from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

documents = [
    "Employees get 20 annual leaves.",
    "Employees get 10 sick leaves.",
    "Employees get 5 casual leaves."
]

# Embedding model load
model = SentenceTransformer("all-MiniLM-L6-v2")

# Documents → vectors
vectors = model.encode(documents)
vectors = np.array(vectors).astype("float32")

# FAISS index
index = faiss.IndexFlatL2(vectors.shape[1])
index.add(vectors)

# User query
query = "How many annual leaves do employees get?"

# Query → vector
query_vector = model.encode([query])
query_vector = np.array(query_vector).astype("float32")

# Search
distances, indices = index.search(query_vector, k=1)

# Get matching document
result = documents[indices[0][0]]

print("Most relevant document:", result)                                                           