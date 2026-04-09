# ECG Data Collection and Preprocessing
# This script handles downloading, loading, preprocessing, and saving ECG data

import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import requests
import os

# Helper: Direct download from PhysioNet if wfdb download fails
def download_record_files(record_name='100'):
    base_url = 'https://physionet.org/files/mitdb/1.0.0'
    extensions = ['dat', 'hea', 'atr']
    for ext in extensions:
        filename = f'{record_name}.{ext}'
        url = f'{base_url}/{filename}?download'
        target_path = os.path.join('data', filename)
        print(f'Downloading {filename} from PhysioNet...')
        response = requests.get(url, stream=True, timeout=(10, 120))
        response.raise_for_status()
        with open(target_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print(f'  Saved {target_path}')

# Step 4: Download MIT-BIH ECG dataset
def download_dataset():
    print("Downloading MIT-BIH Arrhythmia Database...")
    files = [os.path.join('data', f'100.{ext}') for ext in ['dat', 'hea', 'atr']]
    if all(os.path.exists(path) for path in files):
        print('MIT-BIH record 100 already exists in data/. Skipping download.')
        return
    try:
        wfdb.dl_database('mitdb', dl_dir='data', records=['100'])
    except Exception as err:
        print('wfdb download failed:', err)
        print('Falling back to direct PhysioNet download...')
        download_record_files('100')
    print("Download complete!")

# Step 5: Load ECG data
def load_ecg_data(record_name='100'):
    print(f"Loading ECG record {record_name}...")
    record = wfdb.rdrecord(f'data/{record_name}')
    annotation = wfdb.rdann(f'data/{record_name}', 'atr')
    return record, annotation

# Step 6: Visualize ECG signal
def visualize_ecg(record, annotation, record_name='100'):
    print("Visualizing ECG signal...")
    plt.figure(figsize=(15, 5))

    # Plot the ECG signal (first lead)
    plt.plot(record.p_signal[:1000, 0], label='ECG Signal')  # First 1000 samples

    # Plot annotations
    ann_times = annotation.sample[annotation.sample < 1000]
    plt.scatter(ann_times, record.p_signal[ann_times, 0], color='red', label='Annotations')

    plt.xlabel('Sample')
    plt.ylabel('Amplitude')
    plt.title(f'ECG Signal - Record {record_name}')
    plt.legend()
    plt.grid(True)
    plot_path = f'ecg_signal_{record_name}.png'
    plt.savefig(plot_path)
    plt.close()
    print(f'ECG plot saved to {plot_path}')

# Step 7: Clean ECG signal (basic noise removal)
def clean_ecg_signal(signal_data, fs=360):
    print("Cleaning ECG signal...")
    # Apply a bandpass filter (0.5 - 40 Hz) to remove noise
    nyquist = fs / 2
    low = 0.5 / nyquist
    high = 40 / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    cleaned_signal = signal.filtfilt(b, a, signal_data)
    return cleaned_signal

# Step 8: Normalize the signal
def normalize_signal(signal_data):
    print("Normalizing ECG signal...")
    # Z-score normalization
    normalized = (signal_data - np.mean(signal_data)) / np.std(signal_data)
    return normalized

# Step 9: Split ECG into small segments
def split_into_segments(signal_data, segment_length=3600, overlap=0):  # 10 seconds at 360 Hz
    print("Splitting ECG into segments...")
    segments = []
    step = segment_length - overlap
    for i in range(0, len(signal_data) - segment_length + 1, step):
        segment = signal_data[i:i + segment_length]
        segments.append(segment)
    return np.array(segments)

# Step 10: Save processed data
def save_processed_data(segments, filename='processed_ecg_data.npy'):
    print(f"Saving processed data to {filename}...")
    np.save(filename, segments)
    print("Data saved successfully!")

# Main function
def main():
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')

    # Step 4: Download dataset
    download_dataset()

    # Step 5: Load data
    record, annotation = load_ecg_data()

    # Step 6: Visualize original signal
    visualize_ecg(record, annotation)

    # Get the first lead signal
    ecg_signal = record.p_signal[:, 0]

    # Step 7: Clean signal
    cleaned_signal = clean_ecg_signal(ecg_signal)

    # Step 8: Normalize signal
    normalized_signal = normalize_signal(cleaned_signal)

    # Step 9: Split into segments
    segments = split_into_segments(normalized_signal)

    # Step 10: Save processed data
    save_processed_data(segments)

    print("Preprocessing complete! Clean ECG data is ready for the model.")

if __name__ == "__main__":
    main()