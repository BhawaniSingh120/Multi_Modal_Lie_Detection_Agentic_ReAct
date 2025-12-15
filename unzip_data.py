import zipfile
import os

zip_path = "raw_data/RealLifeDeceptionDetection.2016.zip"
extract_path = "raw_data"

if not os.path.exists(extract_path):
    os.makedirs(extract_path)

if os.path.exists(zip_path):
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete.")
else:
    print(f"File not found: {zip_path}")
