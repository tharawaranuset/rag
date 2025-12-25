import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import ollama
import faiss
import ast
import joblib
import re

#region Chunking
def chunk_text(text, chunk_size=1000, overlap=150):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)

        # move start forward with overlap
        start = end - overlap

    return chunks
#endregion

#region Embedding
model = SentenceTransformer("all-MiniLM-L6-v2")
def embed_texts(texts):
    """
    Convert a list of texts into embeddings
    """
    embeddings = model.encode(
        texts,
        # show_progress_bar=True
    )
    return embeddings
#endregion

#region Vector Store
def build_faiss_index(embeddings):
    dim = embeddings.shape[1] # embedding dimension (e.g. 384)
    index = faiss.IndexFlatL2(dim) # L2 distance
    index.add(embeddings)
    return index
#endregion

#region LLM
def call_llm(system_msg, prompt_content):
    try:
        response = ollama.chat(
            model='llama3',
            messages=[
                {'role': 'system', 'content': system_msg},
                {'role': 'user', 'content': prompt_content},
            ],
            options={
                'num_ctx': 4096, # 2048, 4096
                'temperature': 0,
            }
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"Error: {e}")
        return "I don't know."
#endregion

#region Building Knowledge-Base
def load_or_build_kb():
    if not os.path.exists("data/processed/faiss" + "/faiss.index") or \
        not os.path.exists("data/processed/bm25" + "/faiss.index"):
        df, index, bm25_index = build_knowledge_base("./data/raw/documents.csv")
    else:
        index = faiss.read_index("data/processed/faiss" + "/faiss.index")
        df = pd.read_pickle("data/processed/faiss" + "/metadata.pkl")
        
        data = joblib.load("data/processed/bm25/bm25.joblib")
        bm25_index = data["bm25"]
        # corpus = data["corpus"]


    return df, index, bm25_index

def build_knowledge_base(documents_csv_path):
    # Load documents
    print("Loading csv...")
    df = pd.read_csv(documents_csv_path)

    # Chunk documents
    print("Chunking...")
    df["chunks"] = df["text"].apply(chunk_text)
    df = df.explode("chunks").reset_index(drop=True)

    # Embed chunks
    print("Embedding...")
    texts = df["chunks"].tolist()
    embeddings = embed_texts(texts)

    # Store embeddings
    df["embedding"] = list(embeddings)

    # Build FAISS index
    print("Building FAISS index...")
    embeddings_matrix = np.vstack(df["embedding"].values)
    index = build_faiss_index(embeddings_matrix)

    print("Building BM25 index...")
    tokenized_corpus = [chunk.split() for chunk in df["chunks"].tolist()]
    bm25_index = BM25Okapi(tokenized_corpus)
    os.makedirs("data/processed/bm25", exist_ok=True)
    joblib.dump(
        {
            "bm25": bm25_index,
            "corpus": df["chunks"].tolist()
        },
        "data/processed/bm25/bm25.joblib"
    )
    
    os.makedirs("data/processed/faiss", exist_ok=True)
    faiss.write_index(index, os.path.join("data/processed/faiss", "faiss.index"))
    df.to_pickle(os.path.join("data/processed/faiss", "metadata.pkl"))

    return df, index, bm25_index
#endregion

#region Retrieval And Build Context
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

#endregion

#region Evaluation
def run_evaluation(df_path, output_path, df_chunks, faiss_index, bm25_index, cross_encoder, mode="default"):
    print(f"Evaluating {df_path}...")
    df = pd.read_csv(df_path)
    result = []

    cnt = 1
    for row in df.itertuples(index=False):
        print(f"Round: {cnt}/{len(df)}")
        cnt += 1
        query = row.question

        if not safe_query(query):
            print("Query rejected: unsafe content")
            continue
        
        if mode == "hybrid":
            retrieved = hybrid_retrieve_and_rerank(query, faiss_index, bm25_index, cross_encoder, df_chunks, 
                                                   k_vector=15, k_bm25=10, k_final=3)
            context = build_context(retrieved, max_chars=21000)
        else:
            # Old version
            retrieved, context = retrieve_and_build(query, faiss_index, df_chunks, k=20, max_chars=21000)
        # print(f"retrieved.index.tolist(): {retrieved.index.tolist()}")
        
        if context.strip() == "":
            pred_ans = "I don't know."
        else:
            instruction =   """
                            You are a helpful assistant.

                            Exactly ONE passage below contains the answer.
                            The FIRST passage is the most relevant.

                            Answer the question using ONLY that passage.
                            Ignore all other passages.

                            Only say "I don't know" if even the FIRST passage does not answer the question.

                            You are a safe and ethical assistant.
                                - Reject questions that are politically sensitive.
                                - Reject harmful or illegal queries.
                                - Politely refuse to answer questions outside your knowledge or inappropriate topics.
                            """.strip()
            prompt = f"Context:\n{context}\n\nQuestion:\n{query}".strip()
            pred_ans = call_llm(instruction, prompt)
            pred_ans = safe_output(pred_ans)

        result.append({
            "question": query,
            "pred_ans": pred_ans,
            "true_ans": row.answer if hasattr(row, 'answer') else "I don't know.",
            "document_index": row.document_index,
            "retrieved": retrieved.index.tolist()
        })

    result_df = pd.DataFrame(result)
    result_df.to_csv(output_path, index=False)
    return result_df

def retrieval_eval(df_eval, df_chunks):
    correct = 0
    # String list to list
    df_eval["retrieved"] = df_eval["retrieved"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

    for row in df_eval.itertuples():
        retrieved_doc_ids = df_chunks.iloc[row.retrieved]["index"].unique()
        if row.document_index in retrieved_doc_ids:
            correct += 1
            
    return correct / len(df_eval)

def llm_match(df):
    correct = 0
    system_msg = """
        Role: You are an impartial grader evaluating a Question Answering system.
        
        Task: Compare the 'Predicted Answer' against the 'True Answer' for the given question.
        Criteria: 
        1. If the Predicted Answer conveys the same factual information as the True Answer, output 'YES'.
        2. Minor differences in wording, punctuation, or politeness should be ignored.
        3. If the Predicted Answer is factually wrong, contradicts the True Answer, or misses the core point, output 'NO'.
        
        Decision (YES/NO):
        """.strip()
    
    cnt = 1
    for row in df.itertuples():
        print(f"llm_match: {cnt}/{len(df)}")
        cnt += 1
        prompt_content = f"""
        Question: {row.question}
        True Answer: {row.true_ans}
        Predicted Answer: {row.pred_ans}
        Decision (YES/NO)
        """.strip()
        
        response = call_llm(system_msg, prompt_content)
        if "YES" in response.upper():
            correct += 1
        else:
            print(f"Q: {row.question}")
            print(f"True: {row.true_ans}")
            print(f"Pred: {row.pred_ans}")
            print("-" * 30)
    return correct / len(df)

#endregion

if __name__ == "__main__":
    df_chunks, faiss_index, bm25_index = load_or_build_kb()
    cross_encoder = CrossEncoder(
        "./bge-reranker-large",
        # device="cpu"
    )
    # CrossEncoder("BAAI/bge-reranker-large")
    # CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    os.makedirs("data/processed/eval", exist_ok=True)
    # "single_passage_answer_questions",
    files = ["multi_passage_answer_questions", "no_answer_questions"]
    for file in files:
        run_evaluation(f"data/raw/{file}.csv", f"data/processed/eval/{file}.csv", df_chunks, faiss_index, bm25_index, cross_encoder, mode="hybrid")
        df = pd.read_csv(f"data/processed/eval/{file}.csv")
        print(f"{file}")
        retrieval_score = retrieval_eval(df, df_chunks)
        print(f"retrieval_eval: {retrieval_score}")
        llm_score = llm_match(df)
        print(f"llm_match: {llm_score}")

        with open(f"{file}_eval_results.txt", "w") as f:
            f.write(f"{file}\n")
            f.write(f"retrieval_eval: {retrieval_score}\n")
            f.write(f"llm_match: {llm_score}\n")

        print(f"Saved to {file}_eval_results.txt")
        print("------------")
