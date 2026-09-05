# Document Q&A Assistant - Vector Database

## Project
Document Q&A Assistant (RAG) for an Online Education Platform.

## My Role
Member 6 - Vector Database.

## Technology
- Python
- Sentence Transformers
- FAISS
- NumPy

## Approach
Education-related documents are converted into embeddings using
Sentence Transformers. The embeddings are stored in FAISS.
When a user asks a question, the query is converted into an
embedding and FAISS retrieves the most relevant document.

## Testing
The system was tested with 10 sample questions related to
attendance, assignments, exams, certificates, refunds,
enrollment, and grading.