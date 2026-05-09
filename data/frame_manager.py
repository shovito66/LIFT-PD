import time

import numpy as np
import pandas as pd
from IPython.core.display_functions import clear_output
from scipy import signal
from data.dhwt import movement_feature_engineering_dynamic_hop, movement_feature_engineering
from data.utilities import down_sample_df, extract_dfs_for_a_subject, extract_demo_and_sensor_features, \
    remove_column_from_frames, remove_frame_means, convert_frames


def create_frames_with_dynamic_overlap(df, window_size, default_hop_size, reduced_hop_size, target='event_binary',
                                       test_drop=False):
    # if df contains  subject and ID columns the remove those from the df
    if 'Id' in df.columns:
        df.drop(['Id'], axis=1, inplace=True)
    if 'Subject' in df.columns:
        df.drop(['Subject'], axis=1, inplace=True)
    if test_drop and 'Test' in df.columns:
        df.drop(['Test'], axis=1, inplace=True)
    if 'Visit' in df.columns:
        df.drop(['Visit'], axis=1, inplace=True)

    frames = []
    n = len(df)
    i = 0
    in_fog_episode = False

    while i < n:
        end = i + window_size
        if end > n:
            break
        frame = df.iloc[i:end]
        percentage_of_ones = (frame[target] == 1).mean()

        if percentage_of_ones >= 0.5:
            if not in_fog_episode:
                in_fog_episode = True
                hop_size = reduced_hop_size
            else:
                hop_size = reduced_hop_size
        else:
            if in_fog_episode:
                in_fog_episode = False
            hop_size = default_hop_size

        frames.append(frame)
        i += round(hop_size)

    return frames


def dynamic_frame_creation_manager(df_list, df_list_exclude_a_subject, df_val_list,
                                   window_size, hop_size, reduced_hop_size,
                                   drop_acc=True, test_drop=False):
    """
    This function creates frames for both train and test data frames

    Args:
    df_list: list of data frames (test)
    df_list_exclude_a_subject: list of data frames (train)
    df_val_list: list of data frames (validation)
    window_size: window size
    hop_size: hop size (overlap)
    drop_acc: drop accelerometer columns or not

    Returns:
    train_frames: list of frames for train data
    test_frames: list of frames for test data
    """

    test_frames = []
    train_frames = []
    val_frames = []
    acc_cols = ['AccV', 'AccML', 'AccAP']

    dhwt_time = 0
    for df in df_list_exclude_a_subject:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        start_time = time.time()
        frames = create_frames_with_dynamic_overlap(df, window_size, hop_size,
                                                    reduced_hop_size, test_drop=test_drop)
        dhwt_time = dhwt_time + (time.time() - start_time)
        train_frames.extend(frames)
    print(f"Frame Generation Time by using DHWT: {dhwt_time}")

    for df in df_list:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        frames = create_frames_with_dynamic_overlap(df, window_size, hop_size,
                                                    reduced_hop_size, test_drop=test_drop)
        test_frames.extend(frames)

    for df in df_val_list:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        frames = create_frames_with_dynamic_overlap(df, window_size, hop_size,
                                                    reduced_hop_size, test_drop=test_drop)
        val_frames.extend(frames)

    return train_frames, test_frames, val_frames


def preprocess_frames_FE(all_frames, target='event', one_sample_per_window=False, usual_labeling=False):
    fog_labels = []
    majority_labels = []
    modified_frames = []  # frames with feature engineering (1 sample per window)
    if not usual_labeling:
        if not one_sample_per_window:
            # print("One sample per window is False")
            for frame in all_frames:
                # Assuming 'event' is the column name for labels
                if target in frame.columns:
                    percentage_of_ones = (frame['event_binary'] == 1).mean()
                    # Condition 1: All labels are '0'
                    if percentage_of_ones == 0:
                        majority_label = frame[target].mode()[0]
                        majority_labels.append(majority_label)

                        fog_label = 0
                        fog_labels.append(fog_label)

                        modified_frame = frame.drop([target], axis=1)
                        modified_frames.append(modified_frame)

                    # Condition 2: At least 50% of the labels are '1'
                    elif percentage_of_ones >= 0.5:
                        majority_label = frame[target].mode()[0]
                        majority_labels.append(majority_label)

                        fog_label = 1
                        fog_labels.append(fog_label)

                        modified_frame = frame.drop([target], axis=1)
                        modified_frames.append(modified_frame)
                else:
                    # discard the frame
                    continue
        else:
            for frame in all_frames:
                majority_label = frame[target].mode()[0]
                majority_labels.append(majority_label)

                fog_label = frame['event'].mode()[0]
                fog_labels.append(fog_label)

                modified_frame = frame.drop(columns=['event', 'Medication'], axis=1).mean()

                combined = pd.concat([modified_frame, pd.Series({'event': fog_label})])
                modified_frames.append(combined)
    else:
        for frame in all_frames:
            ## this code is mainly for Deep One Class Classifier
            percentage_of_ones = (frame['event_binary'] == 1).mean()
            majority_label = frame[target].mode()[0]
            majority_labels.append(majority_label)
            if percentage_of_ones >= 0.25:
                fog_labels.append(1)
            else:
                fog_labels.append(0)

            modified_frame = frame.drop([target], axis=1)
            modified_frames.append(modified_frame)

    return modified_frames, majority_labels, fog_labels


"""
############################################################################################################
### Usage The following comments are snippets are for traditional frame creation without using DHWT method
"""


def create_frames(df, window_size, hop_size, test_drop=False):
    if len(df) < window_size:
        return []
    if 'Id' in df.columns:
        df.drop(['Id'], axis=1, inplace=True)
    if 'Subject' in df.columns:
        df.drop(['Subject'], axis=1, inplace=True)
    if test_drop and 'Test' in df.columns:
        df.drop(['Test'], axis=1, inplace=True)
    if 'Visit' in df.columns:
        df.drop(['Visit'], axis=1, inplace=True)

    frames = []
    n = len(df)
    for start in range(0, n, hop_size):
        end = start + window_size
        if end > n:
            break
        frame = df.iloc[start:end]
        frames.append(frame)
    return frames


def frame_creation_manager(df_list, df_list_exclude_a_subject, df_val_list,
                           window_size, hop_size, drop_acc=True, test_drop=False):
    test_frames = []
    train_frames = []
    val_frames = []
    acc_cols = ['AccV', 'AccML', 'AccAP']

    non_dhwt_time = 0
    for df in df_list_exclude_a_subject:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        start_time = time.time()
        frames = create_frames(df, window_size, hop_size, test_drop=test_drop)
        non_dhwt_time = non_dhwt_time + (time.time() - start_time)
        train_frames.extend(frames)
    print(f"Frame Generation Time without using DHWT: {non_dhwt_time}")

    for df in df_list:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        frames = create_frames(df, window_size, hop_size, test_drop=test_drop)
        test_frames.extend(frames)

    for df in df_val_list:
        df['Magnitude'] = np.sqrt(df['AccV'] ** 2 + df['AccML'] ** 2 + df['AccAP'] ** 2)
        if drop_acc:
            df.drop(columns=acc_cols, inplace=True)
        frames = create_frames(df, window_size, hop_size, test_drop=test_drop)
        val_frames.extend(frames)

    return train_frames, test_frames, val_frames


"""
### Usage
Add some movement features into the data frames 
"""


def add_movement_into_frames(frames, movement_list, acc_avg_list):
    """
    Add movement values into frames.

    Args:
    - frames (list of pd.DataFrame): The list of frames.
    - movement_list (list): The list of movement values.

    Returns:
    - list: The list of frames with added movement values.
    """
    for i in range(len(frames)):
        # print(frames[i].shape)

        frames[i]['Movement'] = movement_list[i]
        frames[i]['AccV_Avg'] = acc_avg_list[i][0]
        frames[i]['AccML_Avg'] = acc_avg_list[i][1]
        frames[i]['AccAP_Avg'] = acc_avg_list[i][2]
    return frames


def calculate_freezing_index(frames, sampling_freq=128, FB=(3, 8), LB=(0.5, 3)):
    """
    Calculate the Freezing Index for each frame.

    Args:
    - frames (list of pd.DataFrame): The list of frames.
    - sampling_freq (int): The sampling frequency.
    - FB (tuple of int): The freeze band.
    - LB (tuple of int): The locomotor band.

    Returns:
    - list: The list of Freezing Index (FI) values.
    """
    # Initialize list to hold FI values
    FI_values = []

    # Iterate over the frames
    for i in range(len(frames)):
        magnitude = frames[i]['Magnitude'].values

        # Compute the FFT
        f, Pxx = signal.welch(magnitude, fs=sampling_freq, nperseg=len(magnitude))

        # Calculate the Freezing Index (FI)
        FI = np.sum(Pxx[(f >= FB[0]) & (f <= FB[1])]) / np.sum(Pxx[(f >= LB[0]) & (f <= LB[1])])
        frames[i].loc[:, 'FI'] = FI
        FI_values.append(FI)


def frame_generating_pipeline(df_tdcs_full, env_vars, is_dhwt=True):
    down_sample = env_vars['down_sample']
    features_demo = env_vars['features_demo']
    sampling_rate = env_vars['sampling_rate']
    acc_cols = env_vars['acc_cols']
    window_size = env_vars['window_size']
    hop_size = env_vars['hop_size']
    if is_dhwt:
        reduced_hop_size = env_vars['reduced_hop_size']
    # reduced_hop_size = env_vars['reduced_hop_size']
    patient_groups = env_vars['patient_groups']
    test_index = env_vars['test_index']
    validation_subject = []

    # test_index = 1  # index 1--> Test [train-test both are Balanced]
    # train_index = 0

    df_tdcs = df_tdcs_full.copy()
    specific_subject = patient_groups[test_index]  # Test
    tdcs_files_group = df_tdcs.groupby(['Subject', 'Id'])

    df_demo = pd.DataFrame()

    dfs_for_a_tdcs_subject, dfs_tdcs_except_a_subject, _ = extract_dfs_for_a_subject(tdcs_files_group, specific_subject,
                                                                                     validation_subject)

    df_demo, df_sensor_list_train, demo_train_list = extract_demo_and_sensor_features(dfs_tdcs_except_a_subject,
                                                                                      features_demo, df_demo)
    df_demo, df_sensor_list_test, demo_test_list = extract_demo_and_sensor_features(dfs_for_a_tdcs_subject,
                                                                                    features_demo, df_demo)

    if down_sample:
        down_df_sensor_list_train = [down_sample_df(df, sampling_rate, fs_target=64) for df in df_sensor_list_train]
        down_df_sensor_list_test = [down_sample_df(df, sampling_rate, fs_target=64) for df in df_sensor_list_test]
    else:
        down_df_sensor_list_train = df_sensor_list_train
        down_df_sensor_list_test = df_sensor_list_test

    # df_train_sensor_feature_list = [dataframe_feature_engineering(df)
    #                                 for df in down_df_sensor_list_train]
    # df_test_sensor_feature_list = [dataframe_feature_engineering(df)
    #                                for df in down_df_sensor_list_test]
    if is_dhwt:
        tdcs_train_frames, _, _ = dynamic_frame_creation_manager(down_df_sensor_list_test,
                                                                 down_df_sensor_list_train, [],
                                                                 window_size=window_size,
                                                                 hop_size=hop_size, reduced_hop_size=reduced_hop_size,
                                                                 drop_acc=False, test_drop=False)
    else:
        # as usual normal frame creation without using DHWT (DeepOneClassClassifier)
        tdcs_train_frames, _, _ = frame_creation_manager(down_df_sensor_list_test,
                                                            down_df_sensor_list_train, [],
                                                            window_size=int(window_size), hop_size=int(hop_size),
                                                            drop_acc=False, test_drop=False)

    _, tdcs_test_frames, _ = frame_creation_manager(down_df_sensor_list_test,
                                                    down_df_sensor_list_train, [],
                                                    window_size=int(window_size),
                                                    hop_size=int(hop_size), drop_acc=False,
                                                    test_drop=False)

    calculate_freezing_index(tdcs_train_frames)
    calculate_freezing_index(tdcs_test_frames)

    if is_dhwt:
        movement_list_train_grpup, acc_avg_list_train_grpup = movement_feature_engineering_dynamic_hop(
                                                                down_df_sensor_list_train, window_size,
                                                                hop_size, reduced_hop_size=reduced_hop_size,
                                                                acc_cols=['AccV', 'AccML', 'AccAP'])
    else:
        movement_list_train_grpup, acc_avg_list_train_grpup = movement_feature_engineering(down_df_sensor_list_train,
                                                                                           window_size, int(hop_size),
                                                                                           acc_cols=['AccV', 'AccML', 'AccAP'])
    movement_list_train = [item for sublist in movement_list_train_grpup for item in
                           sublist]  # flatten the list, it contains the value for corresponding train frames
    acc_avg_list_train = [item for sublist in acc_avg_list_train_grpup for item in sublist]

    movement_list_test_grpup, acc_avg_list_test_grpup = movement_feature_engineering(down_df_sensor_list_test,
                                                                                     window_size, int(hop_size),
                                                                                     acc_cols=['AccV', 'AccML', 'AccAP'])
    # ------------We are not applyign DHWT into test data that's the following code is commented out----------------
    # movement_list_test_grpup, acc_avg_list_test_grpup   = movement_feature_engineering_dynamic_hop (df_test_sensor_feature_list, window_size,
    #                                                                                     hop_size, reduced_hop_size = reduced_hop_size,
    #                                                                                     acc_cols = ['AccV', 'AccML', 'AccAP'])
    movement_list_test = [item for sublist in movement_list_test_grpup for item in sublist]
    acc_avg_list_test = [item for sublist in acc_avg_list_test_grpup for item in sublist]

    tdcs_train_frames = add_movement_into_frames(tdcs_train_frames, movement_list_train, acc_avg_list_train)
    tdcs_test_frames = add_movement_into_frames(tdcs_test_frames, movement_list_test, acc_avg_list_test)

    clear_output()

    train_frames, train_medication_labels, train_event_labels = preprocess_frames_FE(tdcs_train_frames,
                                                                                     target='Medication')
    test_frames, test_medication_labels, test_event_labels = preprocess_frames_FE(tdcs_test_frames, target='Medication')

    if down_sample:
        train_frames = remove_column_from_frames(train_frames, targets=['event_binary', 'file', 'Test', 'Magnitude'])
        test_frames = remove_column_from_frames(test_frames, targets=['event_binary', 'file', 'Test', 'Magnitude'])
    else:
        train_frames = remove_column_from_frames(train_frames, targets=['event_binary', 'file', 'event', 'Test', 'Magnitude'])
        test_frames = remove_column_from_frames(test_frames, targets=['event_binary', 'file', 'event', 'Test', 'Magnitude'])

        train_frames = remove_column_from_frames(train_frames, targets=['Time', 'StartHesitation', 'Turn', 'Walking'])
        test_frames = remove_column_from_frames(test_frames, targets=['Time', 'StartHesitation', 'Turn', 'Walking'])

    train_frames = remove_column_from_frames(train_frames,
                                             targets=['FI', 'Movement', 'AccV_Avg', 'AccML_Avg', 'AccAP_Avg'])
    test_frames = remove_column_from_frames(test_frames,
                                            targets=['FI', 'Movement', 'AccV_Avg', 'AccML_Avg', 'AccAP_Avg'])

    X_train, Y_train_medication, Y_train_fog_org = convert_frames(train_frames, train_medication_labels,
                                                                  train_event_labels)
    X_test, Y_test_medication, Y_test_fog_org = convert_frames(test_frames, test_medication_labels, test_event_labels)

    if is_dhwt:
        X_train = remove_frame_means(X_train)
        X_test = remove_frame_means(X_test)

    shuffle_train_indices = np.random.permutation(X_train.shape[0])
    shuffle_test_indices = np.random.permutation(X_test.shape[0])

    X_train_scaled_orginal = X_train
    X_test_scaled_orginal = X_test

    if is_dhwt:
        print("Frame Generation completed \n ---> Applied DHWT only into Training data (after removing mean values)")
    else:
        print("Frame Generation completed \n ---> NO DHWT applied")

    return X_train_scaled_orginal, Y_train_fog_org, X_test_scaled_orginal, Y_test_fog_org, shuffle_train_indices, shuffle_test_indices


def print_frames_info(frames, labels, title="Training Frames"):
    """
    Print the frames information (Size, no of normal/fog count) of training/test set

    Args:
    - frames (np.ndarray): The frames. (X)
    - labels (np.ndarray): The labels. (Y)
    - title (str): The title of the frames
    """
    print(f'{title} Frames Info:{frames.shape}')
    print(f'Number of Frames: {frames.shape[0]}')
    print(f'Frame/Window Size: {frames.shape[1]}')
    print(f'Frame Columns/Features: {frames.shape[2]}')
    print(f'Event Distribution: {np.unique(labels, return_counts=True)}')
    print('<===============================================================>\n')
