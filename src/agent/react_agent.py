import torch
import torch.nn as nn
from src.models.vision_expert import VisionExpert
from src.models.audio_expert import AudioExpert
from src.models.text_expert import TextExpert
from transformers import BertTokenizer, Wav2Vec2Processor
import cv2
import numpy as np
import os
import glob
import librosa

class LieDetectionAgent:
    def __init__(self, use_pretrained=True):
        print("Initializing Agents...")
        self.vision_expert = VisionExpert(pretrained=use_pretrained)
        self.audio_expert = AudioExpert()
        self.text_expert = TextExpert()
        
        # Tools
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.audio_processor = self.audio_expert.processor
        
        # Reasoner weights (Simple Weighted Voting initially)
        self.weights = {"vision": 0.4, "audio": 0.4, "text": 0.2}

    def perceive_vision(self, sample_dir):
        """Loads frames and gets vision score."""
        frames = glob.glob(os.path.join(sample_dir, "*.jpg"))
        if not frames:
            return 0.5 # Uncertainty
        
        scores = []
        for frame_path in frames:
            img = cv2.imread(frame_path)
            img = cv2.resize(img, (224, 224))
            img = img / 255.0
            img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
            img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0) # Batch dim
            
            with torch.no_grad():
                 score = self.vision_expert(img_tensor).item()
            scores.append(score)
            
        return np.mean(scores)

    def perceive_audio(self, sample_dir):
        """Loads audio and gets audio score."""
        audio_path = os.path.join(sample_dir, "audio.wav")
        if not os.path.exists(audio_path):
             return 0.5
        
        # Load audio (resample to 16k)
        audio, sr = librosa.load(audio_path, sr=16000)
        
        input_values = self.audio_processor(audio, return_tensors="pt", sampling_rate=16000).input_values
        
        with torch.no_grad():
            score = self.audio_expert(input_values).item()
            
        return score

    def perceive_text(self, sample_dir):
        """Loads transcript and gets text score."""
        text_path = os.path.join(sample_dir, "transcript.txt")
        if not os.path.exists(text_path):
            return 0.5
            
        with open(text_path, 'r') as f:
            text = f.read().strip()
            
        if not text:
            return 0.5
            
        inputs = self.tokenizer(text, return_tensors="pt",  padding=True, truncation=True, max_length=512)
        
        with torch.no_grad():
            score = self.text_expert(inputs["input_ids"], inputs["attention_mask"]).item()
            
        return score

    def run(self, sample_dir):
        print(f"\n--- Analysis of {os.path.basename(sample_dir)} ---")
        
        # 1. Observation
        print(f"Observation: Found multimodal data in {sample_dir}")
        
        # 2. Thought
        print("Thought: I need to consult the Vision, Audio, and Text experts.")
        
        # 3. Action
        v_score = self.perceive_vision(sample_dir)
        print(f"Action: Vision Expert reports Deception Probability: {v_score:.4f}")
        
        a_score = self.perceive_audio(sample_dir)
        print(f"Action: Audio Expert reports Deception Probability: {a_score:.4f}")
        
        t_score = self.perceive_text(sample_dir)
        print(f"Action: Text Expert reports Deception Probability: {t_score:.4f}")
        
        # 4. Reason
        final_score = (
            self.weights["vision"] * v_score +
            self.weights["audio"] * a_score +
            self.weights["text"] * t_score
        )
        
        verdict = "LIE" if final_score > 0.5 else "TRUTH"
        confidence = final_score if verdict == "LIE" else 1 - final_score
        
        print(f"Reasoning: Combining weighted scores (V:{self.weights['vision']}, A:{self.weights['audio']}, T:{self.weights['text']}).")
        print(f"Final Score: {final_score:.4f}")
        print(f"Verdict: {verdict} (Confidence: {confidence:.2%})")
        
        return verdict, final_score

if __name__ == "__main__":
    agent = LieDetectionAgent()
    # Test on a processed sample if exists
    # agent.run("processed_data/train/sample_000")
