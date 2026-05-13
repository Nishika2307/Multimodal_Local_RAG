import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class UnifiedRetriever:
    def __init__(self, manager):
        self.manager = manager
        # This model produces 384-dimensional vectors
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def search(self, query, top_k=2, threshold=0.25):
        """
        Finds the most relevant context and filters out low-quality matches.
        """
        # 1. Convert user query to vector
        query_vector = self.model.encode([query]).astype('float32')
        
        # 2. Match Dimensions (The Fix)
        # If the index was initialized by an image (512), 
        # we must pad this text query (384) to match.
        target_dim = self.manager.index.d
        current_dim = query_vector.shape[1]
        
        if current_dim != target_dim:
            if current_dim < target_dim:
                padding = np.zeros((1, target_dim - current_dim)).astype('float32')
                query_vector = np.hstack((query_vector, padding))
            else:
                query_vector = query_vector[:, :target_dim]
        
        # 3. Normalize and Search
        faiss.normalize_L2(query_vector)
        distances, indices = self.manager.index.search(query_vector, top_k)
        
        # 4. Map and Filter results based on the threshold
        results = []
        for i in range(len(indices[0])):
            score = float(distances[0][i])
            
            # --- THE FIX: Only include results that meet the relevance bar ---
            if score >= threshold:
                idx = indices[0][i]
                if idx != -1 and idx < len(self.manager.metadata):
                    results.append({
                        "score": score,
                        "content": self.manager.metadata[idx]['content'],
                        "source": self.manager.metadata[idx]['source'],
                        "type": self.manager.metadata[idx]['type']
                    })
        
        # If everything is below threshold, results will be empty, 
        # and Mistral will say "I don't know" instead of guessing with cats.
        return results