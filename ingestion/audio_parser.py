import whisper
import torch
import os

class AudioTranscriber:
    def __init__(self):
        # Using 'tiny' for maximum speed on a laptop
        self.model = whisper.load_model("tiny")

    def transcribe(self, audio_path):
        try:
            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"ERROR: File not found at {audio_path}")
                return None

            # Transcribe with Whisper
            result = self.model.transcribe(audio_path, fp16=False) # fp16=False is safer for CPU
            text = result.get("text", "").strip()
            
            if not text:
                print("DEBUG: Whisper found no speech in this file.")
                return "Silent or unrecognized audio content."
                
            return text
        except Exception as e:
            print(f"CRITICAL TRANSCRIPTION ERROR: {str(e)}")
            return None