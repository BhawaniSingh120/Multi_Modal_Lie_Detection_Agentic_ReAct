import os
import json
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
import numpy as np
import librosa

class RLDDBaseDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        if not os.path.exists(data_dir):
            print(f"Warning: Directory {data_dir} does not exist.")
            self.samples = []
        else:
            self.samples = sorted(os.listdir(data_dir))
            # Filter only directories
            self.samples = [s for s in self.samples if os.path.isdir(os.path.join(data_dir, s))]

    def __len__(self):
        return len(self.samples)

    def get_label(self, sample_path):
        label_path = os.path.join(sample_path, "label.json")
        try:
            with open(label_path, 'r') as f:
                data = json.load(f)
            # return 1.0 for Lie, 0.0 for Truth
            return float(data['score'])
        except Exception:
            return 0.0 # Default

class RLDDVisionDataset(RLDDBaseDataset):
    def __init__(self, data_dir, transform=None):
        super().__init__(data_dir)
        self.transform = transform
        
        # Pre-indexing all frames to treat each frame as a training sample
        self.frames = []
        for sample in self.samples:
            sample_path = os.path.join(self.data_dir, sample)
            label = self.get_label(sample_path)
            sample_frames = glob.glob(os.path.join(sample_path, "*.jpg"))
            for frame_path in sample_frames:
                self.frames.append((frame_path, label))
        
        if not self.frames:
            print(f"Warning: No frames found in {data_dir}")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame_path, label = self.frames[idx]
        image = Image.open(frame_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.float32)

class RLDDAudioDataset(RLDDBaseDataset):
    def __init__(self, data_dir, processor, max_length=16000*10): # Max 10s audio
        super().__init__(data_dir)
        self.processor = processor
        self.max_length = max_length

    def __getitem__(self, idx):
        sample_name = self.samples[idx]
        sample_path = os.path.join(self.data_dir, sample_name)
        audio_path = os.path.join(sample_path, "audio.wav")
        label = self.get_label(sample_path)
        
        try:
            audio, sr = librosa.load(audio_path, sr=16000)
        except:
            audio = np.zeros(16000)
            
        input_values = self.processor(audio, sampling_rate=16000, return_tensors="pt").input_values
        input_values = input_values.squeeze(0)
        
        if input_values.size(0) > self.max_length:
            input_values = input_values[:self.max_length]
        else:
            padding = self.max_length - input_values.size(0)
            input_values = torch.nn.functional.pad(input_values, (0, padding))
            
        return input_values, torch.tensor(label, dtype=torch.float32)

class RLDDTextDataset(RLDDBaseDataset):
    def __init__(self, data_dir, tokenizer, max_length=128):
        super().__init__(data_dir)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, idx):
        sample_name = self.samples[idx]
        sample_path = os.path.join(self.data_dir, sample_name)
        text_path = os.path.join(sample_path, "transcript.txt")
        label = self.get_label(sample_path)
        
        try:
            with open(text_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
        except:
            text = ""
            
        if not text:
            text = "[UNK]"
            
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float32)
        }
