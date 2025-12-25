import ollama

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