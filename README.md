# RAG System with Hybrid Retrieval and Reranking

A Retrieval-Augmented Generation (RAG) system that combines vector search, keyword-based retrieval, and neural reranking to answer questions from a knowledge base.

## 🎯 Overview

This project implements a complete RAG pipeline that:
- Builds a searchable knowledge base from documents
- Retrieves relevant passages using hybrid search (semantic + keyword)
- Reranks results using a cross-encoder for better precision
- Generates answers using a local LLM (Llama3)
- Evaluates performance with retrieval and answer accuracy metrics

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Stage 1: Knowledge Base                    │
│  documents.csv → Chunking → Embedding → FAISS + BM25 Index  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    Stage 2: Hybrid Retrieval                 │
│         Query → FAISS (semantic) + BM25 (keyword)            │
│                              ↓                                │
│                   CrossEncoder Reranking                      │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│              Stage 3: Context Building + LLM                 │
│         Top passages → Context → Llama3 → Answer             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                     Stage 4: Evaluation                      │
│         Retrieval Accuracy + Answer Accuracy (LLM Judge)     │
└─────────────────────────────────────────────────────────────┘
```

## 📋 Requirements

### Dependencies
```bash
requirments.txt
```

### External Requirements
- **Ollama** with Llama3 model installed
  ```bash
  ollama pull llama3
  ```
- **CrossEncoder Model**: Place `bge-reranker-large` in project directory

## 📁 Project Structure

```
project/
├── data/
│   ├── raw/
│   │   ├── documents.csv                          # Input documents
│   │   └── single_passage_answer_questions.csv    # Evaluation dataset
│   └── processed/
│       ├── faiss/
│       │   ├── faiss.index                        # Vector index
│       │   └── metadata.pkl                        # Chunk metadata
│       ├── bm25/
│       │   └── bm25.joblib                        # BM25 index
│       └── eval/
│           └── single_passage.csv                 # Evaluation results
├── bge-reranker-large/                             # CrossEncoder model
├── main.py                                         # Main pipeline
├── eval_results.txt                                # Final metrics
└── README.md
```

## 🚀 Quick Start

### 1. Prepare Data
Ensure your `documents.csv` has at least these columns:
```csv
index,text
0,"Your document content here..."
1,"Another document..."
```

### 2. Run the System
```bash
python main.py
```

This will:
1. Build/load the knowledge base
2. Run evaluation on test questions
3. Generate `eval_results.txt` with metrics

### 3. Check Results
```bash
cat eval_results.txt
```

## 🔧 Configuration

### Chunking Parameters
```python
chunk_size = 1000    # words per chunk
overlap = 150        # overlapping words between chunks
```

### Retrieval Parameters
```python
k_vector = 15        # Top-k from FAISS
k_bm25 = 10          # Top-k from BM25
k_final = 3          # Final passages after reranking
max_chars = 21000    # Context length limit
```

### LLM Parameters
```python
model = 'llama3'
num_ctx = 4096       # Context window
temperature = 0      # Deterministic output
```

## 📊 Pipeline Details

### Stage 1: Knowledge Base Construction

**Input:** Raw documents in CSV format

**Process:**
1. **Chunking**: Split documents into overlapping chunks
   - Size: 1000 words
   - Overlap: 150 words (preserves context at boundaries)

2. **Embedding**: Convert chunks to dense vectors
   - Model: `all-MiniLM-L6-v2` (384 dimensions)
   - Fast and efficient for semantic search

3. **Indexing**: Build dual indices
   - **FAISS**: Vector similarity search (L2 distance)
   - **BM25**: Statistical keyword matching
   
**Output:** Persisted indices for fast loading

### Stage 2: Hybrid Retrieval + Reranking

**Why Hybrid?**
- FAISS captures semantic similarity
- BM25 catches exact keyword matches
- Union provides high recall

**Reranking:**
- CrossEncoder (`bge-reranker-large`) scores all candidates
- More accurate than bi-encoder but slower (acceptable at this scale)
- Returns top-k most relevant passages

### Stage 3: Answer Generation

**Context Building:**
- Concatenates top passages with labels
- First passage marked as "BEST PASSAGE"
- Limited by character budget

**LLM Instruction:**
```
You are a helpful assistant.

Exactly ONE passage below contains the answer.
The FIRST passage is the most relevant.

Answer the question using ONLY that passage.
Ignore all other passages.

Only say "I don't know" if even the FIRST passage 
does not answer the question.
```

**Rationale:** Clear instruction reduces hallucination and improves factual grounding.

### Stage 4: Evaluation

**Retrieval Evaluation:**
- Checks if correct document appears in retrieved chunks
- Metric: Recall@k (did we retrieve the right document?)

**Answer Evaluation:**
- Uses LLM as a judge (impartial grader)
- Compares predicted vs. true answer
- Accounts for paraphrasing and minor wording differences
- Metric: Accuracy (is the answer correct?)

## 📈 Evaluation Metrics

The system reports two key metrics:

1. **Retrieval Accuracy**: Percentage of queries where the correct document was retrieved
2. **Answer Accuracy**: Percentage of questions answered correctly (judged by LLM)

Example output:
```
single_passage
retrieval_eval: 0.85
llm_match: 0.78
```

## 🎛️ Usage Modes

### Mode A: Vector-Only (Baseline)
```python
retrieved, context = retrieve_and_build(query, faiss_index, df_chunks, k=20)
```
Uses only FAISS for retrieval.

### Mode B: Hybrid (Recommended)
```python
retrieved = hybrid_retrieve_and_rerank(
    query, faiss_index, bm25_index, df_chunks,
    k_vector=15, k_bm25=10, k_final=3
)
```
Combines FAISS + BM25 + CrossEncoder reranking.

## 🔍 Key Functions

| Function | Purpose |
|----------|---------|
| `chunk_text()` | Split text into overlapping chunks |
| `embed_texts()` | Convert text to vector embeddings |
| `build_faiss_index()` | Create vector search index |
| `hybrid_retrieve_and_rerank()` | Main retrieval pipeline |
| `build_context()` | Assemble context from passages |
| `call_llm()` | Query Llama3 for answers |
| `retrieval_eval()` | Measure retrieval accuracy |
| `llm_match()` | Measure answer accuracy |

## 🎓 Design Decisions

### Why Overlapping Chunks?
Prevents important information from being split across chunk boundaries.

### Why Hybrid Search?
- FAISS alone misses exact keyword matches
- BM25 alone misses semantic similarity
- Hybrid approach gets best of both worlds

### Why CrossEncoder?
Bi-encoders (like FAISS) are fast but less accurate for ranking. CrossEncoders jointly encode query and passage for better relevance scoring.

### Why "BEST PASSAGE" Label?
Explicitly guides the LLM to prioritize the most relevant passage, reducing confusion from multiple contexts.