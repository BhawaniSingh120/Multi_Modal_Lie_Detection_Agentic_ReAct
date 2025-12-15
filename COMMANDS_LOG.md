# Project Command History

Here is the list of terminal commands to set up, run, and train the system from scratch.

## 1. Project Setup
```powershell
# Create directory structure
mkdir raw_data processed_data src src\preprocessing src\models src\agent src\training notebooks

# Move the dataset zip to raw_data (Assuming it is in the root)
Move-Item -Path "RealLifeDeceptionDetection.2016.zip" -Destination "raw_data"
```

## 2. Unzip Dataset
*Note: We used a Python script for this.*
```powershell
python unzip_data.py
```

## 3. Install Dependencies
```powershell
# Install core libraries
pip install -r requirements.txt

# Install packages for Training Notebooks
pip install nbformat ipykernel notebook
```
*Note: If `ffmpeg` is missing, you must install it separately and add it to PATH.*

## 4. Run ETL (Data Processing)
```powershell
# Run on a few samples (Demo)
python main.py --run-etl --demo

# Run on the FULL dataset (Required for training)
python main.py --run-etl
```

## 5. Run the System (Inference)
```powershell
# Test the agent on processed data
python main.py
```

## 6. Training (Jupyter Notebooks)
To train the models, you need to launch Jupyter.
```powershell
# Start Jupyter Notebook
jupyter notebook
```
*Then open `notebooks/train_vision.ipynb`, `train_audio.ipynb`, etc.*
