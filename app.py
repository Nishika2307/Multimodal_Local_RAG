import streamlit as st
import os
from utils import ensure_dirs, is_supported
from ingestion.text_parser import TextParser
from ingestion.image_parser import ImageParser
from ingestion.audio_parser import AudioTranscriber
from embedding_manager import EmbeddingManager
from retriever import UnifiedRetriever
from generator import LocalGenerator

# 1. Setup Environment
ensure_dirs()
st.set_page_config(page_title="Offline Multimodal RAG", layout="wide")

# 2. Initialize Components (Cached for performance)
@st.cache_resource
def load_system():
    embed_mgr = EmbeddingManager()
    embed_mgr.load_index()
    
    # Path to your Mistral model
    model_path = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    gen = LocalGenerator(model_path)
    
    return embed_mgr, gen

embed_mgr, generator = load_system()
retriever = UnifiedRetriever(embed_mgr)

# 3. Sidebar: Multimodal Ingestion
with st.sidebar:
    st.header("📤 Upload Knowledge")
    uploaded_files = st.file_uploader("Select PDF, DOCX, Images, or Audio", 
                                    accept_multiple_files=True)
    
    if st.button("Process & Index"):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Processing multimodal data..."):
                text_p = TextParser()
                img_p = ImageParser()
                audio_p = AudioTranscriber()
                
                for uploaded_file in uploaded_files:
                    # Save file locally
                    save_path = os.path.join("data", uploaded_file.name)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Initialize variables to prevent NameError and logic skips
                    content = None
                    m_type = None
                    file_name_lower = uploaded_file.name.lower()
                    
                    # --- Text Logic (PDF/DOCX) ---
                    if file_name_lower.endswith('.pdf'):
                        content = text_p.parse_pdf(save_path)
                        m_type = "text"
                    elif file_name_lower.endswith('.docx'):
                        content = text_p.parse_docx(save_path)
                        m_type = "text"
                        
                    # --- Image Logic (CLIP + BLIP Bridge) ---
                    
                    elif file_name_lower.endswith(('.png', '.jpg', '.jpeg')):
                        # 1. Generate visual vector (for similarity search)
                        img_embed = img_p.get_image_embedding(save_path)
                        
                        # 2. Generate a text description/caption
                        with st.status(f"Analyzing Image: {uploaded_file.name}...", expanded=False):
                            visual_description = img_p.get_image_description(save_path)
                        
                        # 3. Create a searchable text string that includes the filename
                        # This allows the text-retriever to find the image by name
                        content = f"File: {uploaded_file.name}. Visual Analysis: {visual_description}"
                        
                        # Add visual vector to FAISS
                        embed_mgr.add_to_index(img_embed, {
                            "content": content, 
                            "source": uploaded_file.name, 
                            "type": "image"
                        })
                        
                        # 4. CRITICAL: Also add a text-based embedding of the description
                        # This ensures that text queries like "find the cat image" work perfectly.
                        text_anchor_embed = retriever.model.encode(content)
                        embed_mgr.add_to_index(text_anchor_embed, {
                            "content": content,
                            "source": uploaded_file.name,
                            "type": "image"
                        })
                        continue # Skip to next file
                        
                    # --- Audio Logic (Now supports WhatsApp .mp4) ---
                    elif file_name_lower.endswith(('.mp3', '.wav', '.m4a', '.flac', '.mp4')):
                        with st.status(f"Transcribing Audio: {uploaded_file.name}...", expanded=False):
                            content = audio_p.transcribe(save_path)
                            # Ensure content isn't just an empty string
                            if content:
                                content = content.strip()
                        m_type = "audio"
                    
                    # --- Final Embedding Step ---
                    # Added explicit check for content length to avoid indexing empty strings
                    if content and len(content) > 0 and m_type:
                        text_embed = retriever.model.encode(content)
                        embed_mgr.add_to_index(text_embed, {
                            "content": content, 
                            "source": uploaded_file.name, 
                            "type": m_type
                        })
                    else:
                        st.error(f"Failed to extract meaningful content from {uploaded_file.name}. Please check if the file is corrupted or silent.")
                
                embed_mgr.save_index()
                st.success(f"Successfully indexed {len(uploaded_files)} files!")

# 4. Main Chat Interface
st.title("🤖 Local Multimodal Assistant")
query = st.text_input("Ask anything about your Terraform docs, images, or audio:")

if query:
    if len(embed_mgr.metadata) == 0:
        st.error("The database is empty. Please upload and index files first!")
    else:
        with st.spinner("Searching and generating answer..."):
            # Search using the 0.25 threshold we set in retriever.py
            context_results = retriever.search(query, top_k=2, threshold=0)
            
            if not context_results:
                st.warning("No highly relevant context found. The answer below is based on general knowledge.")
                context_text = ""
            else:
                context_text = ""
                for res in context_results:
                    context_text += f"\n--- Source: {res['source']} ({res['type']}) ---\n{res['content']}\n"
            
            # Trim to fit the 7B model's context window
            context_text = context_text[:8000] 
            
            answer = generator.generate(query, context_text)
            
            st.markdown("### 📝 Answer")
            st.write(answer)
            
            if context_results:
                with st.expander("📚 View Retrieved Sources"):
                    for res in context_results:
                        st.info(f"**{res['source']}** (Match: {res['score']:.2f})\n\n{res['content'][:500]}...")