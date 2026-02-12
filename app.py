import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

embeddings = np.load("embeddings.npy")

with open("documents.txt", "r", encoding="utf-8") as f:
    documents = f.readlines()

def retrieve_top_k(query_embedding, embeddings, k=10):
    similarities = cosine_similarity(query_embedding.reshape(1, -1), embeddings)[0]
    top_k_indices = similarities.argsort()[-k:][::-1]
    return [(documents[i], float(similarities[i])) for i in top_k_indices]

def get_query_embedding(query):
    # placeholder query embedding
    return np.random.rand(embeddings.shape[1])

st.title("Information Retrieval using Document Embeddings")
query = st.text_input("Enter your query:")

if st.button("Search"):
    q_emb = get_query_embedding(query)
    results = retrieve_top_k(q_emb, embeddings, k=10)

    st.write("### Top 10 Relevant Documents:")
    for doc, score in results:
        st.write(f"- **{doc.strip()}** (Score: {score:.4f})")
