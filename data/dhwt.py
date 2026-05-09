'''
############################################################################################################
This is the implementation of the Dynamic Hop Window Transformation (DHWT) method
############################################################################################################
'''
import numpy as np


def extract_movement_from_accelerometer_dynamic_hop(df, window_size, default_hop_size,
                                                    reduced_hop_size, acc_cols=['AccV', 'AccML', 'AccAP']):
    """
    Extracts movement from accelerometer data.

    Args:
    - df (pd.DataFrame): The DataFrame to process.
    - window_size (int): The window size for rolling statistics.
    - hop_size (int): The hop size for rolling statistics.
    - acc_cols (list of str): List of accelerometer column names to calculate features for.

    Returns:
    - list: The list of movement values.
    - np.ndarray: The array of average accelerometer values.
    """

    acc = df[acc_cols].values
    movement = [max(abs(acc[0, 0]), abs(acc[0, 1]), abs(acc[0, 2]))]

    n = len(df)
    # print(movement)

    for i in range(1, len(acc)):
        x_now, y_now, z_now = acc[i]
        x_pre, y_pre, z_pre = acc[i - 1]
        movement.append(max(abs(x_now - x_pre), abs(y_now - y_pre), abs(z_now - z_pre)))

    avg_signal = []
    avg_signal_pre = 0
    avg_signal = []

    acc_avg = np.empty((0, 3))  # shape (0, acc.shape[1])

    i = 0
    in_fog_episode = False

    while i < n:
        start = i
        end = start + window_size
        # Skip the last frame if it's smaller than the window size
        if end > n:
            break
        avg_signal.append(avg_signal_pre * 0.9 + 0.1 * (np.sum(movement[start: end]) / window_size))

        avg_signal_pre = avg_signal[-1]

        acc_avg = np.r_[acc_avg, np.mean(acc[start:end], axis=0)[:, np.newaxis].T]

        frame = df.iloc[start:end]
        percentage_of_ones = (frame['event_binary'] == 1).mean()

        # Dynamically adjust hop size based on the FOG condition
        if percentage_of_ones >= 0.5:  # Entering or continuing a FOG episode
            if not in_fog_episode:  # Entering a FOG episode; 1st window of a FOG episode
                in_fog_episode = True
                # fog_episodes_start_indices.append(i)  # Mark the start of a FOG episode
                hop_size = reduced_hop_size  # Increase the overlap
            else:
                # Continue with increased overlap (reduced hope size) if already in a FOG episode
                hop_size = reduced_hop_size
        else:  # Outside of a FOG episode
            if in_fog_episode:
                in_fog_episode = False  # Mark the end of a FOG episode
            hop_size = default_hop_size  # Revert to default hop size
        i += round(hop_size)

    return avg_signal, acc_avg


def movement_feature_engineering_dynamic_hop(df_list, window_size, default_hop_size,
                                             reduced_hop_size, acc_cols=['AccV', 'AccML', 'AccAP']):
    movement_list = []
    acc_avg_list = []

    for df in df_list:
        movement, acc_avg = extract_movement_from_accelerometer_dynamic_hop(df, window_size, default_hop_size,
                                                                            reduced_hop_size, acc_cols)
        movement_list.append(movement)
        acc_avg_list.append(acc_avg)
    return movement_list, acc_avg_list


##-----------------Traditional Gait Feature Engineering without using  Dynamic Hop Window Transformation (DHWT) Method code-----------------##

def movement_feature_engineering(df_list, window_size, hop_size, acc_cols=['AccV', 'AccML', 'AccAP'], ):
    movement_list = []
    acc_avg_list = []

    for df in df_list:
        movement, acc_avg = extract_movement_from_accelerometer(df, window_size, hop_size, acc_cols)
        movement_list.append(movement)
        acc_avg_list.append(acc_avg)

    return movement_list, acc_avg_list


def extract_movement_from_accelerometer(df, window_size, hop_size, acc_cols=['AccV', 'AccML', 'AccAP']):
    """
    Extracts movement from accelerometer data.

    Args:
    - df (pd.DataFrame): The DataFrame to process.
    - window_size (int): The window size for rolling statistics.
    - hop_size (int): The hop size for rolling statistics.
    - acc_cols (list of str): List of accelerometer column names to calculate features for.

    Returns:
    - list: The list of movement values.
    - np.ndarray: The array of average accelerometer values.
    """

    acc = df[acc_cols].values
    movement = [max(abs(acc[0, 0]), abs(acc[0, 1]), abs(acc[0, 2]))]

    n = len(df)
    # print(movement)

    for i in range(1, len(acc)):
        x_now, y_now, z_now = acc[i]
        x_pre, y_pre, z_pre = acc[i - 1]
        movement.append(max(abs(x_now - x_pre), abs(y_now - y_pre), abs(z_now - z_pre)))

    avg_signal = []
    avg_signal_pre = 0
    avg_signal = []

    acc_avg = np.empty((0, 3))  # shape (0, acc.shape[1])

    for start in range(0, n, hop_size):
        end = start + window_size
        # Skip the last frame if it's smaller than the window size
        if end > n:
            break

        avg_signal.append(avg_signal_pre * 0.9 + 0.1 * (np.sum(movement[start: end]) / window_size))

        avg_signal_pre = avg_signal[-1]

        acc_avg = np.r_[acc_avg, np.mean(acc[start:end], axis=0)[:, np.newaxis].T]

    return avg_signal, acc_avg



