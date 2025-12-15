
import os
import argparse
import json
import glob
import numpy as np
import cv2
import torch
import whisper
import shutil
import random
from moviepy import VideoFileClip
from tqdm import tqdm
from pathlib import Path

def extract_audio(video_path, audio_path):
    """Extracts audio from video file and saves as .wav"""
    try:
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path, logger=None, codec='pcm_s16le', ffmpeg_params=["-ac", "1", "-ar", "16000"]) # 16kHz mono
        video.close()
        return True
    except Exception as e:
        print(f"Error extracting audio from {video_path}: {e}")
        return False

def extract_frames(video_path, output_dir, num_frames=10):
    """Extracts n frames from the video uniformly."""
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
             print(f"Error reading frames from {video_path}")
             return False
        
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_path = os.path.join(output_dir, f"frame_{i}.jpg")
                cv2.imwrite(frame_path, frame)
        cap.release()
        return True
    except Exception as e:
        print(f"Error extracting frames from {video_path}: {e}")
        return False

def transcribe_audio(model, audio_path, text_path):
    """Transcribes audio using Whisper."""
    try:
        result = model.transcribe(audio_path)
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(result['text'])
        return True
    except Exception as e:
        print(f"Error transcribing {audio_path}: {e}")
        return False

def run_etl(raw_data_dir, output_dir, limit=None):
    # Setup paths
    clips_dir = os.path.join(raw_data_dir, "Real-life_Deception_Detection_2016", "Clips")
    classes = {"Truthful": 0, "Deceptive": 1}
    
    # Load Whisper Model
    print("Loading Whisper model...")
    model = whisper.load_model("base") 
    
    # Collect all samples first to split them
    all_samples = []
    
    for class_name, score in classes.items():
        class_dir = os.path.join(clips_dir, class_name)
        video_files = glob.glob(os.path.join(class_dir, "*.mp4"))
        print(f"Found {len(video_files)} {class_name} videos.")
        
        for vf in video_files:
            all_samples.append({
                "path": vf,
                "label": "lie" if score == 1 else "truth",
                "score": score,
                "filename": os.path.basename(vf)
            })

    # Shuffle and Split
    random.seed(42) # Reproducibility
    random.shuffle(all_samples)
    
    if limit:
        all_samples = all_samples[:limit]
        
    split_idx = int(0.8 * len(all_samples))
    train_samples = all_samples[:split_idx]
    test_samples = all_samples[split_idx:]
    
    if limit: # If demo, just put everything in train or split evenly
        if len(all_samples) < 5:
            train_samples = all_samples
            test_samples = []

    splits = {"train": train_samples, "test": test_samples}
    
    print(f"Processing {len(train_samples)} Train and {len(test_samples)} Test samples...")

    for split_name, samples in splits.items():
        if not samples: continue
        
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        
        for i, sample in enumerate(tqdm(samples, desc=f"Processing {split_name}")):
            # Use original filename as ID if possible, or index
            # User sample: sample_001. Let's stick to sample_ID but keep filename in metadata
            sample_clean_name = os.path.splitext(sample['filename'])[0]
            # sample_dir = os.path.join(split_dir, sample_clean_name) # Option A: Use filename
            sample_dir = os.path.join(split_dir, f"sample_{i:03d}") # Option B: standard ID
            
            os.makedirs(sample_dir, exist_ok=True)
            
            # Paths
            video_path = sample['path']
            audio_path = os.path.join(sample_dir, "audio.wav")
            text_path = os.path.join(sample_dir, "transcript.txt")
            label_path = os.path.join(sample_dir, "label.json")
            
            # 1. Label
            label_data = {
                "label": sample["label"],
                "score": sample["score"],
                "original_filename": sample["filename"]
            }
            with open(label_path, 'w') as f:
                json.dump(label_data, f)
            
            # 2. Extract Audio
            if not os.path.exists(audio_path):
                extract_audio(video_path, audio_path)
            
            # 3. Transcribe
            if not os.path.exists(text_path) and os.path.exists(audio_path):
                transcribe_audio(model, audio_path, text_path)
            
            # 4. Extract Frames
            extract_frames(video_path, sample_dir, num_frames=5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run on a small subset")
    args = parser.parse_args()
    
    raw_dir = "raw_data"
    proc_dir = "processed_data"
    
    limit = 4 if args.demo else None
    
    run_etl(raw_dir, proc_dir, limit=limit)
