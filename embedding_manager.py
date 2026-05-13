import faiss
import numpy as np
import pickle
import os

class EmbeddingManager:
    def __init__(self, dimension=None): 
        # We start with None so the index can adapt to the first file uploaded
        self.dimension = dimension
        self.index = None
        self.metadata = []
        self.index_path = "index/multimodal.index"
        self.meta_path = "index/metadata.pkl"

    def add_to_index(self, embedding, meta):
        """Adds a vector to the database, handling dimension mismatches automatically."""
        # Convert to float32 and ensure it's a 2D array
        vector = np.array([embedding]).astype('float32')
        
        # 1. Initialize the index if it doesn't exist yet
        if self.index is None:
            self.dimension = vector.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)
            print(f"🚀 Initialized FAISS index with dimension: {self.dimension}")

        # 2. Handle Dimension Mismatch (Multimodal Padding)
        current_dim = vector.shape[1]
        if current_dim != self.dimension:
            if current_dim < self.dimension:
                # Pad text vector (384) with zeros to match image vector (512)
                padding = np.zeros((1, self.dimension - current_dim)).astype('float32')
                vector = np.hstack((vector, padding))
            else:
                # Truncate if somehow the vector is larger than the index
                vector = vector[:, :self.dimension]
        
        # 3. Normalize and Add
        faiss.normalize_L2(vector) # Ensures Cosine Similarity
        self.index.add(vector)
        self.metadata.append(meta)

    def save_index(self):
        """Saves the database to the disk for offline persistence."""
        if self.index is None:
            return
            
        if not os.path.exists('index'):
            os.makedirs('index')
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"✅ Index saved with {len(self.metadata)} entries.")

    def load_index(self):
        """Loads the database from the disk."""
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            self.dimension = self.index.d # Sync dimension with loaded index
            with open(self.meta_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"📂 Index loaded successfully (Dim: {self.dimension}).")