import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import pipeline

class ImageParser:
    def __init__(self):
        """
        Initializes dual models: 
        1. CLIP for vector search (mathematical understanding).
        2. BLIP for captioning (textual description for the LLM).
        """
        # Set device (CPU is default for VivoBook, but CUDA is used if available)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. CLIP model for generating search vectors (512 dimensions)
        self.clip_model = SentenceTransformer('clip-ViT-B-32', device=self.device)

        # 2. BLIP model for generating human-readable descriptions
        # 'base' version is used to ensure it runs smoothly on your laptop
        self.captioner = pipeline(
            "image-to-text", 
            model="Salesforce/blip-image-captioning-base", 
            device=self.device
        )

    def get_image_embedding(self, image_path):
        """Generates a mathematical vector for retrieval."""
        img = Image.open(image_path).convert("RGB")
        # Optimization: Pre-resize for the CLIP encoder
        img.thumbnail((448, 448)) 
        
        with torch.no_grad():
            embedding = self.clip_model.encode(
                img, 
                convert_to_numpy=True, 
                show_progress_bar=False
            )
        return embedding

    def get_image_description(self, image_path):
        """Generates a detailed text description using beam search."""
        try:
            # Adding parameters to force a longer, more detailed output
            result = self.captioner(
                image_path, 
                max_new_tokens=100,      # Increase token limit for more words
                generate_kwargs={
                    "num_beams": 5,      # Uses 'Beam Search' to find better descriptions
                    "repetition_penalty": 1.5 # Prevents the model from repeating itself
                }
            )
            description = result[0]['generated_text']
            return description
        except Exception as e:
            return f"Error analyzing image: {str(e)}"