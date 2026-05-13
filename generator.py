from llama_cpp import Llama
import os

class LocalGenerator:
    def __init__(self, model_path):
        """
        Initializes the local LLM with balanced settings to prevent Segmentation Faults.
        """
        # Set context to 3072: A "Goldilocks" zone that is larger than the 
        # default but smaller than the 4096 that caused your crash.
        self.context_window = 3072
        
        self.llm = Llama(
            model_path=model_path,
            n_ctx=self.context_window, 
            # On a laptop, offloading too many layers to a small GPU can cause SegFaults.
            # We set this to 0 for maximum stability, or a low number (like 10) if you have 4GB+ VRAM.
            n_gpu_layers=0,
            # Reducing threads to 4 to prevent CPU 'choking' and race conditions.
            n_threads=4,
            # Enable mmap to load the model more efficiently from disk
            use_mmap=True
        )

    def generate(self, query, context):
        """
        Generates a grounded response with strict context length management.
        """
        # Strictly limit the context string to stay well within the n_ctx=3072 limit.
        # Roughly 1 token = 4 characters, so 8000 chars is ~2000 tokens.
        max_chars = 8000 
        if len(context) > max_chars:
            context = context[:max_chars] + "..."

        prompt = f"""[INST] You are an offline assistant. Use the provided context to answer the query. 
If the answer isn't in the context, say you don't know. 

Context:
{context}

Query: {query} [/INST]"""
        
        try:
            output = self.llm(
                prompt, 
                max_tokens=512, # Shorter response length for faster, safer inference
                stop=["[/INST]"], 
                echo=False,
                temperature=0.1 # Even lower for maximum technical accuracy
            )
            return output['choices'][0]['text'].strip()
        except Exception as e:
            return f"Error during generation: {str(e)}. Try reducing the number of uploaded files."