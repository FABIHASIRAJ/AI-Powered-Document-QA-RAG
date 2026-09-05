# from sentence_transformers import SentenceTransformer
# import numpy as np
# import faiss


# # ==========================================
# # 1. SAMPLE EDUCATION DOCUMENTS
# # ==========================================

# documents = [
#     "Students must maintain at least 75% attendance to complete a course.",
#     "Assignments must be submitted by Sunday at 11:59 PM every week.",
#     "Students can withdraw from a course within 7 days of enrollment.",
#     "Final exams are conducted at the end of each semester.",
#     "Students receive a certificate after successfully completing a course.",
#     "Course refunds are available within 14 days of enrollment.",
#     "Late assignments may receive a grade penalty.",
#     "Students can enroll in courses through the online education portal.",
#     "The standard duration of an online course is 8 weeks.",
#     "Course grades are based on assignments, quizzes, and final examinations."
# ]


# # ==========================================
# # 2. LOAD EMBEDDING MODEL
# # ==========================================

# print("Loading embedding model...")

# model = SentenceTransformer("all-MiniLM-L6-v2")


# # ==========================================
# # 3. CONVERT DOCUMENTS INTO EMBEDDINGS
# # ==========================================

# print("Creating document embeddings...")

# vectors = model.encode(documents)

# vectors = np.array(vectors).astype("float32")


# # ==========================================
# # 4. CREATE FAISS VECTOR DATABASE
# # ==========================================

# dimension = vectors.shape[1]

# index = faiss.IndexFlatL2(dimension)

# index.add(vectors)

# print("FAISS database created successfully!")
# print("Number of documents:", index.ntotal)


# # ==========================================
# # 5. SEARCH FUNCTION
# # ==========================================

# def search_documents(query, k=1):

#     # Basic error handling
#     if not query or not query.strip():
#         print("Error: Please enter a valid question.")
#         return

#     # Convert user question into embedding
#     query_vector = model.encode([query])

#     query_vector = np.array(query_vector).astype("float32")

#     # Search FAISS
#     distances, indices = index.search(query_vector, k)

#     print("\nMost relevant documents:\n")

#     # Display results
#     for i in range(k):

#         document_index = indices[0][i]

#         distance = distances[0][i]

#         result = documents[document_index]

#         print(f"{i + 1}. {result}")
#         print(f"Similarity distance: {distance:.4f}")
#         print()


# # ==========================================
# # 6. TEST QUESTIONS
# # ==========================================

# print("\n====================================")
# print("DOCUMENT Q&A ASSISTANT")
# print("====================================")


# # Test 1
# query = "What attendance is required?"

# print("\nQuestion:", query)

# search_documents(query)


# # Test 2
# query = "When are assignments due?"

# print("Question:", query)

# search_documents(query)


# # Test 3
# query = "Can I get a refund for my course?"

# print("Question:", query)

# search_documents(query)


# # ==========================================
# # 7. INTERACTIVE USER INPUT
# # ==========================================

# print("\n====================================")a
# print("ASK YOUR OWN QUESTION")
# print("Type 'exit' to stop.")
# print("====================================")

# while True:

#     query = input("\nEnter your question: ")

#     if query.lower() == "exit":
#         print("Goodbye!")
#         break

#     search_documents(query)


from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


# ==========================================
# 1. SAMPLE EDUCATION DOCUMENTS
# ==========================================

documents = [
    "Students must maintain at least 75% attendance to complete a course.",
    "Assignments must be submitted by Sunday at 11:59 PM every week.",
    "Students can withdraw from a course within 7 days of enrollment.",
    "Final exams are conducted at the end of each semester.",
    "Students receive a certificate after successfully completing a course.",
    "Course refunds are available within 14 days of enrollment.",
    "Late assignments may receive a grade penalty.",
    "Students can enroll in courses through the online education portal.",
    "The standard duration of an online course is 8 weeks.",
    "Course grades are based on assignments, quizzes, and final examinations."
]


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 3. CONVERT DOCUMENTS INTO EMBEDDINGS
# ==========================================

print("Creating document embeddings...")

vectors = model.encode(documents)
vectors = np.array(vectors).astype("float32")


# ==========================================
# 4. CREATE FAISS VECTOR DATABASE
# ==========================================

dimension = vectors.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(vectors)

print("FAISS database created successfully!")
print("Number of documents:", index.ntotal)


# ==========================================
# 5. CREATE TEST RESULTS FILE
# ==========================================

results_file = open("test_results.txt", "w", encoding="utf-8")

results_file.write("DOCUMENT Q&A ASSISTANT - TEST RESULTS\n")
results_file.write("=" * 50 + "\n\n")


# ==========================================
# 6. SEARCH FUNCTION
# ==========================================

def search_documents(query, k=1):

    # Basic error handling
    if not query or not query.strip():

        message = "Error: Please enter a valid question."

        print(message)
        results_file.write(message + "\n")

        return

    # Convert user question into embedding
    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    # Search FAISS
    distances, indices = index.search(query_vector, k)

    print("\nMost relevant documents:\n")

    results_file.write("\nQuestion: " + query + "\n")
    results_file.write("Most relevant document(s):\n")

    # Display and save results
    for i in range(k):

        document_index = indices[0][i]
        distance = distances[0][i]
        result = documents[document_index]

        print(f"{i + 1}. {result}")
        print(f"Similarity distance: {distance:.4f}")
        print()

        results_file.write(f"{i + 1}. {result}\n")
        results_file.write(f"Similarity distance: {distance:.4f}\n")

    results_file.write("-" * 50 + "\n")


# ==========================================
# 7. TEST QUESTIONS
# ==========================================

print("\n====================================")
print("DOCUMENT Q&A ASSISTANT")
print("====================================")


# Test 1
query = "What attendance is required?"

print("\nQuestion:", query)
search_documents(query)


# Test 2
query = "When are assignments due?"

print("Question:", query)
search_documents(query)


# Test 3
query = "Can I get a refund for my course?"

print("Question:", query)
search_documents(query)


# ==========================================
# 8. INTERACTIVE USER INPUT
# ==========================================

print("\n====================================")
print("ASK YOUR OWN QUESTION")
print("Type 'exit' to stop.")
print("====================================")

while True:

    query = input("\nEnter your question: ")

    if query.lower() == "exit":

        print("Goodbye!")

        results_file.write("\nTesting completed.\n")
        results_file.close()

        break

    search_documents(query)