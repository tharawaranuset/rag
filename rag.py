import faiss
import joblib
from sentence_transformers import CrossEncoder
from chunking import chunk_text
from embedding import embed_texts, is_disallowed_semantic
from evaluation import llm_match, retrieval_eval, run_evaluation
from vector_store import build_faiss_index
from llm import call_llm
import numpy as np
import pandas as pd
from retrieval import retrieve, build_context
import os
from rank_bm25 import BM25Okapi

def load_or_build_kb():
    if not os.path.exists("data/processed/faiss" + "/faiss.index"):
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

if __name__ == "__main__":
    df_chunks, faiss_index, bm25_index = load_or_build_kb()
    cross_encoder = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        # device="cpu"
    )
    # CrossEncoder("BAAI/bge-reranker-large")
    # CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    os.makedirs("data/processed/eval", exist_ok=True)

    files = ["single_passage_answer_questions", "multi_passage_answer_questions", "no_answer_questions"]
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
