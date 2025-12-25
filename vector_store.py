import faiss

def build_faiss_index(embeddings):
    dim = embeddings.shape[1] # embedding dimension (e.g. 384)
    index = faiss.IndexFlatL2(dim) # L2 distance
    index.add(embeddings)
    return index

