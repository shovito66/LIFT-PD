import os
from datetime import time

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import butter, filtfilt
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

import time


def extract_dfs_for_a_subject(subject_id_tdcs_grouped, specific_subject, validation_subject):
    """
    Extract all DataFrames for a specific subject from a grouped DataFrame.
    Args:
    subject_id_tdcs_grouped (DataFrameGroupBy): Grouped DataFrame.
    specific_subject (list): The specific subject to extract DataFrames for.
    Returns:
    list: A list of DataFrames for the specific subject.
    """
    # Placeholder list to hold your DataFrames
    dfs_for_subject = []
    dfs_excluding_subject = []
    dfs_validation_subject = []

    # Iterate over the groups
    for (subject, id), group in subject_id_tdcs_grouped:
        if subject in specific_subject:
            # print(subject)
            dfs_for_subject.append(group)
        elif subject in validation_subject:
            dfs_validation_subject.append(group)
        else:
            dfs_excluding_subject.append(group)
    return dfs_for_subject, dfs_excluding_subject, dfs_validation_subject


def extract_demo_and_sensor_features(df_list, features_demo, df_demo):
    # df_list=>tdcs_list
    df_sensor_list = []
    df_demo_list = []
    for i in range(len(df_list)):
        first_row_df_demo = pd.DataFrame(df_list[i].iloc[0][features_demo]).transpose()
        # if i<2:
        #     print(df_list[i].iloc[0][features_demo])
        df_demo_list.append(first_row_df_demo)
        first_row_df_demo.reset_index(drop=True, inplace=True)
        # Concatenate row_df with df_demo
        df_demo = pd.concat([df_demo, first_row_df_demo], ignore_index=True)

        # print(first_row_df_demo)

        # Remove 'id' and 'Subject' from the list of columns to drop
        features_to_drop = [col for col in features_demo if
                            col not in ['Id', 'Subject', 'event', 'event_binary', 'Medication']]
        df_sensor = df_list[i].drop(columns=features_to_drop)

        df_sensor_list.append(df_sensor)

    # print(len(df_demo_list))
    # print(df_demo_list)

    return df_demo, df_sensor_list, df_demo_list


def butter_lowpass_filter(data, cutoff, fs, order):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


# Define the Butterworth bandpass filter functions
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a


def apply_butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = signal.lfilter(b, a, data)
    return y


def down_sample_df(df, sample_rate, fs_target):
    down_scale_factor = int(sample_rate / fs_target)

    id = df['Id'].values[0]
    subject = df['Subject'].values[0]
    visit = df['Visit'].values[0]
    test = df['Test'].values[0]
    medication = df['Medication'].values[0]

    # print(f"Down sampling for Id: {id}")
    # Calculate the Nyquist frequency for the target sampling rate
    nyquist_freq = fs_target / 2

    # Set the cutoff frequency slightly lower than the Nyquist frequency
    # cutoff_freq = nyquist_freq * 0.9

    df_down_sample = pd.DataFrame()
    df_down_sample['AccV'] = signal.decimate(df['AccV'], down_scale_factor)
    df_down_sample['AccML'] = signal.decimate(df['AccML'], down_scale_factor)
    df_down_sample['AccAP'] = signal.decimate(df['AccAP'], down_scale_factor)

    df_down_sample['Id'] = id
    df_down_sample['Subject'] = subject
    df_down_sample['file'] = id
    df_down_sample['Visit'] = visit
    df_down_sample['Test'] = test
    df_down_sample['Medication'] = medication

    df_down_sample['event_binary'] = df['event_binary'][::down_scale_factor].values

    return df_down_sample


def print_details_df_list(df_list):
    for i in range(len(df_list)):
        print(df_list[i].shape)
        print(df_list[i]['event'].value_counts())
        print(df_list[i]['Medication'].value_counts())
        print('-------------------\n')


def remove_column_from_frames(all_frames, targets=['event']):
    modified_frames = []
    for frame in all_frames:
        # Assuming 'event' is the column name for labels
        modified_frame = frame.drop(targets, axis=1)
        modified_frames.append(modified_frame)

    return modified_frames


def convert_frames(frames, medication_labels, event_labels):
    # print(type(frames))
    frames_np = [frame.to_numpy() for frame in frames]
    frames_3d = np.stack(frames_np, axis=0)
    medication_labels = (np.array(medication_labels))
    event_labels = (np.array(event_labels))
    return frames_3d, medication_labels, event_labels


def remove_frame_means(data):
    """
    Subtract the mean of each frame from itself for each column individually.

    Args:
        data (np.array): 3D numpy array with shape (num_frames, frame_size, num_columns).

    Returns:
        np.array: Adjusted data with frame means removed.
    """
    # Calculate the mean for each frame for each column
    frame_means = data.mean(axis=1, keepdims=True)

    # Subtract the mean from each frame
    adjusted_data = data - frame_means

    return adjusted_data


def scale_columnwise_fulldata(X):
    """
    Scales each feature across all windows (columnwise scaling for full dataset).
    :param X: A 3D numpy array where the first dimension is the window index,
              the second dimension is the window size,
              and the third dimension is the number of features.
    :return: Scaled version of X.
    """
    nsamples, nx, ny = X.shape
    # Reshape to 2D array where each row is a feature across all windows
    X_reshaped = X.transpose(2, 0, 1).reshape(ny, -1).T

    # Initialize the scaler and scale each feature
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_reshaped)

    # Reshape back to original shape
    return X_scaled.T.reshape(ny, nsamples, nx).transpose(1, 2, 0)


def scale_dataframe_columns(dataframes, exclude_columns, scaler=None):
    """
    Scales the columns of each DataFrame in a list except for specified columns to exclude.

    Parameters:
    - dataframes (list of pd.DataFrame): The list of DataFrames to process.
    - exclude_columns (list of str): The columns to exclude from scaling.
    - scaler (object): An instance of a scaler from sklearn. Preprocessing (default: StandardScaler()).
    Returns:
    - list of pd.DataFrame: The list of DataFrames with scaled columns, excluding the specified ones.
    """
    if scaler is None:
        scaler = StandardScaler()

    # Iterate over each DataFrame
    for df in dataframes:
        # Identify columns to scale
        cols_to_scale = df.columns.difference(exclude_columns)

        # Scale these columns if there are any to scale
        if cols_to_scale.size > 0:
            df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    return dataframes


def get_score(conf_matrix):
    if len(conf_matrix) == 1:
        return 1, 1, 1, 1, 0
    tn = conf_matrix[0][0]
    tp = conf_matrix[1][1]
    fn = conf_matrix[1][0]
    fp = conf_matrix[0][1]
    print(f'TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}')

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f_1 = 2 * (precision * recall) / (precision + recall)
    specificity = tn / (tn + fp)

    # take 3 decimal points
    # precision = math.ceil(precision * 10000) / 10000
    # recall = math.ceil(recall * 10000) / 10000
    # f_1 = math.ceil(f_1 * 10000) / 10000

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    # accuracy = math.ceil(accuracy * 10000) / 10000
    loss = 1 - accuracy
    print(
        f'Precision: {precision}, Recall: {recall}, F1: {f_1}, Accuracy: {accuracy}, Loss: {loss}, Specificity: {specificity}')
    return precision, recall, f_1, accuracy, loss, specificity


def mask_signal(signal, mask_ratio):
    """
    Masks a portion [random points, not a segment] of the input signal by replacing values with zeros.

    Args:
        signal (np.ndarray): Input signal of shape (sequence_length, num_features).
        mask_ratio (float): Ratio of values to be masked, between 0 and 1.

    Returns:
        tuple:
            - masked_signal (np.ndarray): Masked input signal.
            - mask_vector (np.ndarray): Binary masking vector indicating masked positions.
    """
    # signal shape: (batch_size, sequence_length, channels)
    mask = np.random.rand(
        *signal.shape) < mask_ratio  # Random mask based on the mask_ratio, True for values to be masked
    mask_vector = tf.cast(mask, tf.float32)  # Convert to float tensor
    masked_signal = signal * (1 - mask_vector)  # Apply mask by element-wise multiplication
    return masked_signal, mask_vector


def mask_segment_by_axis(signal, mask_length, all_axis=True):
    """
    Masks a random segment of the input signal across all/single axes.
    The function smartly selects a starting point to ensure the masked segment
    does not exceed the sequence length

    Args:
    signal (np.ndarray): Input signal of shape (batch_size, sequence_length, channels).
    mask_length (int): Number of consecutive samples to mask (mask_time*sampling_rate).

    Returns:
    tuple:
    - masked_signal (np.ndarray): Masked input signal.
    - mask_vector (np.ndarray): Binary masking vector indicating masked positions.
    """
    # Initialize the mask_vector with ones
    mask_vector = np.ones(signal.shape)

    batch_size, sequence_length, _ = signal.shape
    max_start_index = sequence_length - mask_length

    for i in range(batch_size):
        # Choose a random start point for each sample in the batch
        start_point = np.random.randint(0, max_start_index + 1)

        print(start_point)
        if not all_axis:
            # Randomly select one axis (channel) to apply the mask
            selected_axis = np.random.randint(3)
            # Set the mask to 0 for the segment of length mask_ratio on the selected axis
            mask_vector[i, start_point:start_point + mask_length, selected_axis] = 0
        else:
            # Set the mask to 0 for the segment of length mask_ratio
            mask_vector[i, start_point:start_point + mask_length, :] = 0

    # Apply the mask
    masked_signal = signal * mask_vector

    # Convert mask_vector to TensorFlow tensor if needed elsewhere
    mask_vector_tf = tf.cast(mask_vector, tf.float32)

    return masked_signal, mask_vector_tf


def test_model(model, X_test, Y_test, is_dht=True):
    y_pred = model.predict(X_test)
    y_pred = (y_pred > 0.5).astype(int)
    if not is_dht:
        y_pred = np.argmax(y_pred, axis=1)

    # unique y_pred values count
    print(np.unique(y_pred, return_counts=True))
    conf_matrix = confusion_matrix(Y_test, y_pred)

    precision, recall, f_1, accuracy, loss, specificity = get_score(conf_matrix)
    return precision, recall, f_1, accuracy, loss, y_pred, specificity


def push_test_results_ssl_supervised_KGroup(model, X_test, Y_test, results,
                                            label_rate, group_no, exp_no,
                                            pretrained_time, fine_tuned_time, epoch_no, is_dht=True):
    start_time = time.time()
    precision, recall, f_1, accuracy, loss, y_pred, specificity = test_model(model, X_test, Y_test, is_dht=is_dht)
    end_time = time.time()
    results.append({
        'label_ratio': label_rate,
        'group_no': group_no,
        'Experiment_No': exp_no,  # mask_all_axis
        'precision': precision,
        'recall': recall,
        'f_1': f_1,
        'specificity': specificity,
        'accuracy': accuracy,
        'loss': loss,
        'Train_Epoch-Batch': epoch_no,  # pre-fine EPOCH, pre-fine- Batch
        'train_time': pretrained_time,
        'fine_tuned_time': fine_tuned_time,
        'test_time': end_time - start_time

    })
    return y_pred


def export_LOSO_results(result, filename):
    df = pd.DataFrame(result)
    df.to_csv(f'{filename}_results.csv', index=False)


def export_CSV(data, filename, filepath):
    df = pd.DataFrame(data)
    df.to_csv(f'{filepath}/{filename}.csv', index=False)


def export_time_csv(timelist, data, filename, filepath, col='time'):
    df = pd.DataFrame(data)
    df[col] = timelist
    df.to_csv(f'{filepath}/{filename}.csv', index=False)
    return df


def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_numpy_array(data, filename, filepath):
    os.makedirs(filepath, exist_ok=True)
    np.save(f'{filepath}/{filename}.npy', data)


def load_numpy_array(filename, filepath):
    return np.load(f'{filepath}/{filename}.npy')


def generate_patient_group(group_option=None):
    groups = {
        'age': [
            ['194d1d', '220a17', '231c3b', '242a3e', '251738', '2a39f8', '3b2b7a', '4b39ac',
             '4dc2f8', '4f13b4', '516a67', '54ee6e', '7fcee9', '8db7dd', 'a03db7', 'a80ae4',
             'c8e721', 'd9312a', 'e39bc5', 'f686f0'],  # young <=70, count=20

            ['24a59d', '2c98f7', '2d57c2', '312788', '31d269', '48fd62', '4ba1d3', '4bb5d0'
             '4ca9b3', '5c0b8a', '66341b', '79011a', '93f49f', '9f85da', 'af82b2', 'b19f77',
             'bc3908', 'c7fee4', 'e8919c', 'f62eec']  # old >70, count=20
        ],

        'severity': [
            ['220a17', '231c3b', '2a39f8', '2c98f7', '3b2b7a', '4ca9b3', '4dc2f8', '4f13b4',
             '516a67', '54ee6e', 'a03db7', 'a80ae4', 'c8e721', '194d1d'],  # mild, count=14

            ['242a3e', '24a59d', '251738', '2d57c2', '312788', '31d269', '48fd62', '4b39ac',
             '4ba1d3', '4bb5d0', '5c0b8a', '66341b', '79011a', '7fcee9', '8db7dd', '93f49f',
             '9f85da', 'af82b2', 'b19f77', 'bc3908', 'c7fee4', 'd9312a', 'e39bc5', 'e8919c',
             'f62eec', 'f686f0']  # severe, count=26
        ],
        'gender': [
            ['220a17', '231c3b', '242a3e', '24a59d', '251738', '2a39f8', '2c98f7', '2d57c2',
             '31d269', '3b2b7a', '48fd62', '4b39ac', '4ba1d3', '4bb5d0', '4ca9b3', '516a67',
             '5c0b8a', '66341b', '79011a', '7fcee9', '8db7dd', '93f49f', '9f85da', 'a03db7',
             'a80ae4', 'af82b2', 'c7fee4', 'd9312a', 'e39bc5', 'e8919c', 'f62eec', 'f686f0'],  # male, count=32

            ['194d1d', '312788', '4dc2f8', '4f13b4', '54ee6e', 'b19f77', 'bc3908', 'c8e721']  # female, count=8

        ],
        'random': [
            ['4bb5d0', '2a39f8', 'c8e721', '516a67', '251738', '24a59d',
             '9f85da', '4ca9b3', '66341b', '48fd62', '7fcee9', 'bc3908', '231c3b', '220a17', '2d57c2', '54ee6e',
             'af82b2', 'b19f77', 'e39bc5', 'f686f0'],

            ['79011a', '4f13b4', '3b2b7a', 'a03db7', '93f49f', '4dc2f8',
             '4ba1d3', 'e8919c', '242a3e', 'f62eec', 'c7fee4', '312788', 'a80ae4', '5c0b8a', '31d269', '4b39ac',
             'd9312a', '2c98f7', '8db7dd', '194d1d']
        ]

    }

    print(group_option)

    if group_option == 'age':
        return groups['age']
    elif group_option == 'severity':
        return groups['severity']
    elif group_option == 'gender':
        return groups['gender']
    else:
        return groups['random']

