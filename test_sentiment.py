import torch
from transformers import pipeline

print("Checking device availability...")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")

# Use device 0 for CUDA if available, -1 for CPU
device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {device} ({'CUDA' if device == 0 else 'CPU'})")

try:
    print("Loading sentiment analysis pipeline...")
    classifier = pipeline("text-classification",
                          model="j-hartmann/emotion-english-distilroberta-base",
                          top_k=None,
                          device=device)
    
    print("Testing sentiment analysis...")
    result = classifier("I love this!")
    print("Result:", result)
    print("✅ Sentiment analysis is working correctly!")
    
except Exception as e:
    print(f"❌ Error: {e}")