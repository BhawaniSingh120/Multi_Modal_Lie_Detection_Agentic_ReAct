# Multi-Modal Lie Detection System (Agentic ReAct Approach)

This project implements a **Multi-Modal Lie Detection System** using an **Agentic ReAct (Reasoning + Acting) Approach**. The system integrates visual, audio, and textual data to analyze potential deception, leveraging specialized "expert" models and a central agent to orchestrate the decision-making process.

## 🚀 Features

- **Multi-Modal Analysis**: Combines insights from:
  - **Vision**: Facial feature analysis (using MobileNetV2 embeddings).
  - **Audio**: Speech pattern analysis (using Whisper for transcription and feature extraction).
  - **Text**: Linguistic analysis (using TF-IDF/Embeddings).
- **Agentic ReAct Framework**: A central agent iteratively reasons and acts (invokes experts) to reach a final verdict.
- **ETL Pipeline**: Automated extraction, transformation, and loading of raw video datasets.
- **Explainability**: The agent provides a chain-of-thought, explaining *why* it reached a specific conclusion.

## 📂 Project Structure

```
├── main.py                     # Entry point for the system
├── requirements.txt            # Python dependencies
├── src/
│   ├── agent/
│   │   └── react_agent.py      # The ReAct Agent logic
│   ├── models/                 # Expert models
│   │   ├── audio_expert.py
│   │   ├── text_expert.py
│   │   └── vision_expert.py
│   ├── preprocessing/
│   │   └── etl_pipeline.py     # Data processing pipeline
│   └── training/
│       └── dataset.py          # Dataset loading utilities
├── raw_data/                   # Place raw videos here
└── processed_data/             # Output folder for processed features
```

## 🛠️ Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/your-username/Multi_model_lie_detection_Agentic_ReAct_Approach.git
    cd Multi_model_lie_detection_Agentic_ReAct_Approach
    ```

2.  **Create and activate a virtual environment** (optional but recommended):
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/Mac
    source .venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

    *Note: You may need to install `ffmpeg` separately for audio/video processing if it's not on your system.*

## 🏁 Usage

The system is controlled via `main.py`.

### 1. Run the ETL Pipeline
First, you need to preprocess your raw data. Place your videos in the `raw_data/` directory (or ensure the script points to the correct location).

```bash
python main.py --run-etl
```
*Use `--demo` to run on a small subset for testing.*

### 2. Run the Agent
Once data is processed, run the agent to perform lie detection on the processed samples.

```bash
python main.py
```

### Combined Command
You can run both steps in sequence:

```bash
python main.py --run-etl --demo
```

## 🧠 How It Works

1.  **Preprocessing**: The ETL pipeline extracts audio, video frames, and transcripts from the raw video files.
2.  **Expert Analysis**: Specialized models (Vision, Audio, Text) analyze their respective modalities and generate embeddings/features.
3.  **ReAct Loop**:
    - The **Agent** observes the input.
    - It **Thoughts**: "I need to check the visual cues first."
    - It **Acts**: Calls the `VisionExpert`.
    - It **Observes**: Receives confidence scores/embeddings from the expert.
    - It repeats this for other modalities.
4.  **Final Decision**: The agent aggregates the evidence and outputs a verdict (Truth/Deception) with a confidence score.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
