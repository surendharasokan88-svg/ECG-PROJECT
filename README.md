# ECG Arrhythmia Classification Project - Data Collection and Preprocessing Module

## Overview
This module handles data collection and preprocessing for ECG signals using the MIT-BIH Arrhythmia Database.

## Step-by-Step Guide for Beginners

### Step 1: Install Python
1. Go to https://www.python.org/downloads/
2. Download the latest Python version for Windows
3. Run the installer
4. **Important**: Check the box "Add Python to PATH" during installation
5. Click "Install Now"
6. Verify installation by opening Command Prompt and typing: `python --version`

### Step 2: Install Required Libraries
After installing Python, open Command Prompt and run:
```
pip install -r requirements.txt
```

### Step 3: Open VS Code and Set Up Project
1. Open VS Code
2. Go to File > Open Folder
3. Select the "ECG PROJECT" folder on your Desktop
4. The project structure should look like:
```
ECG PROJECT/
├── ecg_preprocessing.py
├── requirements.txt
└── data/ (will be created automatically)
```

### Step 4-10: Run the Preprocessing Script
1. In VS Code, open `ecg_preprocessing.py`
2. Click the "Run" button or press F5
3. The script will:
   - Download MIT-BIH dataset (record 100)
   - Load ECG data
   - Visualize the signal
   - Clean noise
   - Normalize
   - Split into segments
   - Save processed data as `processed_ecg_data.npy`

### What Each Step Does

- **Data Download**: Downloads ECG records from PhysioNet
- **Data Loading**: Reads ECG signals and annotations using wfdb
- **Visualization**: Shows the ECG waveform with matplotlib
- **Noise Removal**: Applies bandpass filter (0.5-40 Hz)
- **Normalization**: Standardizes signal amplitude
- **Segmentation**: Splits long signals into 10-second segments
- **Saving**: Stores processed data for model training

### Output Files
- `data/100.dat` and `data/100.hea`: Raw ECG data
- `processed_ecg_data.npy`: Clean, normalized ECG segments ready for modeling

### Troubleshooting
- If `pip install` fails, try `python -m pip install -r requirements.txt`
- If download fails, check internet connection
- For visualization issues, ensure matplotlib backend is set up

## Next Steps
The processed data (`processed_ecg_data.npy`) is ready for the Mamba model training stage.