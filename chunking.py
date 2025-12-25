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