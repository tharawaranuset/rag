import re

import numpy as np
from embedding import embed_texts

def retrieve(query, index, df, k=5):
    # 1. Embed query
    query_embedding = embed_texts([query])
    # 2. Vector search
    distances, indices = index.search(query_embedding, k)
    # print(f"indices: {indices}")
    # 3. Retrieve chunks
    retrieved_df = df.iloc[indices[0]].copy()
    retrieved_df["distance"] = distances[0]

    # print(retrieved_df.columns)
    return retrieved_df

def build_context(retrieved_df, max_chars=3000):
    context = ""
    for i, row in retrieved_df.iterrows():
        prefix = "BEST PASSAGE:\n" if context == "" else "PASSAGE:\n"
        chunk = prefix + row["chunks"]
        if len(context) + len(chunk) > max_chars:
            break
        context += chunk + "\n\n"
    return context.strip()

def retrieve_and_build(query, index, df, k=5, max_chars=3000):
    # Helper function
    retrieved = retrieve(query, index, df, k=k)
    context = build_context(retrieved, max_chars=max_chars)

    return retrieved, context

def safe_query(query):
    banned_patterns = [
        r"\bviolence\b",
        r"\bhate speech\b",
        r"\bpolitic(al)?\b",
        r"\bterrorism\b"
    ]
    for pattern in banned_patterns:
        if re.search(pattern, query, flags=re.IGNORECASE):
            return False
    return True

def safe_output(text):
    banned_words = ["violence", "hate", "terrorism"]
    for word in banned_words:
        if word in text.lower():
            return "I'm sorry, I cannot answer that."
    return text

def hybrid_retrieve_and_rerank(query, faiss_index, bm25_index, cross_encoder, df, k_vector=20, k_bm25=20, k_final=5):
    """
    Hybrid search: Vector + BM25 -> CrossEncoder reranking
    """
    # 1. Vector Search
    query_embedding = embed_texts([query])
    distances, indices_vector = faiss_index.search(query_embedding, k_vector)
    vector_results = set(indices_vector[0].tolist())
    
    # 2. BM25 Search
    tokenized_query = query.split()
    bm25_scores = bm25_index.get_scores(tokenized_query)
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:k_bm25]
    bm25_results = set(top_bm25_indices.tolist())
    
    # 3. Combine (Union of both)
    combined_indices = list(vector_results.union(bm25_results))
    
    # 4. Rerank with CrossEncoder
    pairs = [[query, df.iloc[idx]["chunks"]] for idx in combined_indices]
    rerank_scores = cross_encoder.predict(pairs)
    
    # 5. Get top-k after reranking
    sorted_indices = np.argsort(rerank_scores)[::-1][:k_final]
    final_indices = [combined_indices[i] for i in sorted_indices]
    final_scores = [rerank_scores[i] for i in sorted_indices]
    
    # 6. Build result DataFrame
    retrieved_df = df.iloc[final_indices].copy()
    retrieved_df["rerank_score"] = final_scores
    
    return retrieved_df
