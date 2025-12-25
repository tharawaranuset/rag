import ast
import pandas as pd
from llm import call_llm
from retrieval import hybrid_retrieve_and_rerank, build_context, retrieve_and_build, safe_output, safe_query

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