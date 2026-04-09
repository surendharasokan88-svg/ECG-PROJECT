import numpy as np

# Load processed ECG data and save the first segment as CSV
processed = np.load('processed_ecg_data.npy')
first_segment = processed[0]
np.savetxt('ecg_segment.csv', first_segment, delimiter=',')
print('Saved ecg_segment.csv with shape', processed.shape)
