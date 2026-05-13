import os

def ensure_dirs():
    """Creates necessary directories if they don't exist."""
    dirs = ['data', 'index', 'models', 'ingestion']
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created directory: {d}")

def get_file_type(file_path):
    """Returns the extension of the file."""
    return os.path.splitext(file_path)[1].lower()

def is_supported(file_path):
    """Checks if the file type is supported by our RAG."""
    supported = ['.pdf', '.docx', '.jpg', '.jpeg', '.png', '.mp3', '.wav']
    return get_file_type(file_path) in supported