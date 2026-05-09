"""
Identify FoG Episodes from my test data (Y_test)
Latency: difference between actual start and first FoG frame detected within a FoG episode
"""

import ast
import time
from statistics import mode

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
import torch
import torch.nn as nn
from data.data_visualizer import plot_activity_threshold_effect
from data.utilities import export_CSV
from model.mean_teacher import Supervised1D, get_device

from model.semi_supervised import Supervised1D, evaluate, LabeledDataset


def identify_fog_episodes(Y_test):
    """
    This function identifies the TRUE fog episodes from the test data--> Ground truth Y_test
    Args:
    Y_test: test data labels
    Returns:
    fog_episodes: list of tuples (start, end) of fog episodes
    """
    fog_episodes = []
    start_idx = None

    for i, label in enumerate(Y_test):

        if label == 1 and start_idx is None:
            start_idx = i  # Start of a new FOG episode
        elif label == 0 and start_idx is not None:
            fog_episodes.append((start_idx, i - 1))  # End of the current FOG episode
            start_idx = None

    if start_idx is not None:  # If the last window is a FOG episode
        fog_episodes.append((start_idx, len(Y_test) - 1))

    return fog_episodes


def calculate_detection_performance(y_test, y_pred, fog_episodes):
    """
    This function calculates the detection performance of the model
    Args:
    y_test: test data labels
    y_pred: predicted labels
    fog_episodes: list of tuples (start, end) of fog episodes
    Returns:
    percent_detected_episodes: percentage of detected episodes
    percent_detected_windows: percentage of detected windows in the fog episodes
    episode_details: list of dictionaries containing details for each episode
    """
    detected_episodes = 0
    total_fog_windows = 0
    detected_fog_windows = 0
    episode_details = []  # To store details for each episode
    latencies = []  # To store latencies for each episode

    for start, end in fog_episodes:
        episode_labels = y_test[start:end + 1]
        episode_predictions = y_pred[start:end + 1]

        episode_total_windows = len(episode_labels)

        episode_detected_windows = sum(episode_predictions)

        total_fog_windows += episode_total_windows

        detected_fog_windows += episode_detected_windows

        # Calculate latency (difference between actual start and first detected within the episode)
        first_detection_index = next((i for i, x in enumerate(episode_predictions) if x), None)
        if first_detection_index is not None:
            latency = first_detection_index  # Latency in terms of index difference from start
            # detected_episodes += 1
        else:
            latency = None  # No detection within the episode

        if episode_detected_windows > 0:  # If at least one window in the episode is detected
            is_current_episode_detected = 1
            detected_episodes += 1
        else:
            is_current_episode_detected = 0

        # percentage of detected windows in the current episode
        percentage_detected_windows = (episode_detected_windows / episode_total_windows) * 100

        # Store details for this episode
        episode_details.append({
            'latency': latency,
            'total_Fog_windows': episode_total_windows,
            'detected_Fog_windows': episode_detected_windows,
            'percentages_detected_windows': percentage_detected_windows,
            'start_idx': start,
            'end_idx': end,
            'is_detected': is_current_episode_detected,

        })

    sensitivity_in_totalFog_episodes = detected_episodes / len(fog_episodes) if len(fog_episodes) > 0 else 0
    sensitivity_in_totalFog_windows = detected_fog_windows / total_fog_windows if total_fog_windows > 0 else 0

    if len(fog_episodes) > 0:
        percent_detected_episodes = (detected_episodes / len(fog_episodes)) * 100
    else:
        percent_detected_episodes = 0  # or any default value you prefer

    if total_fog_windows > 0:
        percent_detected_windows = (detected_fog_windows / total_fog_windows) * 100
    else:
        percent_detected_windows = 0  # or any default value you prefer

    return percent_detected_episodes, percent_detected_windows, episode_details, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows


# Identify False FOG Episodes and Their Durations
def identify_false_fog_episodes(y_test, y_pred):
    """
    This function identifies the false fog episodes from the test data Y_test and predicted labels y_pred
    Args:
    y_test: test data labels
    y_pred: predicted labels
    Returns:
    false_fog_episodes: list of tuples (start, end) of false fog episodes
    """
    false_fog_episodes = []
    start_idx = None
    for i, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
        # Start of a falsely predicted FOG episode
        if true_label == 0 and pred_label == 1 and start_idx is None:
            start_idx = i
        # End of the false FOG episode
        elif (true_label == 1 or pred_label == 0) and start_idx is not None:
            false_fog_episodes.append((start_idx, i - 1))
            start_idx = None
    # Handle case where the last window is part of a false FOG episode
    if start_idx is not None:
        false_fog_episodes.append((start_idx, len(y_pred) - 1))
    return false_fog_episodes


def calculate_episode_durations(episodes):
    """
    This function calculates the duration of the episodes (can fog or non-fog/false positives)
    Args:
    episodes: list of tuples (start, end) of episodes
    Returns:
    durations: list of episode durations
    total_duration: total duration of all episodes
    """
    durations = [end - start + 1 for start, end in episodes]
    total_duration = sum(durations)
    return durations, total_duration


def calculate_FalseFoG_distances_to_true_fog(false_fog_episodes, true_fog_episodes):
    false_fog_details = []

    for false_start, false_end in false_fog_episodes:
        episode_details = {'false_start': false_start, 'false_end': false_end}

        # Calculate distances to previous and next true FOG episodes
        previous_true_episodes = [end for start, end in true_fog_episodes if end < false_start]
        next_true_episodes = [start for start, end in true_fog_episodes if start > false_end]

        distance_to_previous = false_start - max(previous_true_episodes) - 1 if previous_true_episodes else None
        distance_to_next = min(next_true_episodes) - false_start - 1 if next_true_episodes else None

        episode_details['distance_to_previous'] = distance_to_previous
        episode_details['distance_to_next'] = distance_to_next

        # Determine which distance is smaller and add to episode_details
        if distance_to_previous is not None and distance_to_next is not None:
            closest_distance = min(distance_to_previous, distance_to_next)
            closest_to = 'previous' if closest_distance == distance_to_previous else 'next'
        elif distance_to_previous is not None:
            closest_distance = distance_to_previous
            closest_to = 'previous'
        elif distance_to_next is not None:
            closest_distance = distance_to_next
            closest_to = 'next'
        else:
            closest_distance = None
            closest_to = None

        episode_details['closest_distance'] = closest_distance
        episode_details['closest_to'] = closest_to

        false_fog_details.append(episode_details)

    return false_fog_details


def preceding_closest_false_alarm_Distance_FromTrueFogEpisode(false_fog_episodes, true_fog_episodes):
    closest_FP_details = []

    # Iterate through each true FOG episode
    for true_start, true_end in true_fog_episodes:
        distances = []

        # Check preceding false positive episodes
        preceding_fps = [(fp_start, fp_end) for fp_start, fp_end in false_fog_episodes if fp_end < true_start]
        if preceding_fps:
            closest_preceding_fp = max(preceding_fps,
                                       key=lambda x: x[1])  # Get the FP episode with the maximum end index
            distance = (true_start - closest_preceding_fp[
                1]) - 1  # Calculate distance (take nearest preceding FP from true FOG episode)
            distances.append(distance)

        # Determine the closest FP distance for the current true FOG episode
        if distances:
            # closest_distance_details.append(min(distances))
            closest_FP_details.append(
                {
                    'true_Episode_start': true_start,
                    'true_Episode_end': true_end,
                    'Closest_FP_episode_start': closest_preceding_fp[0],
                    'Closest_FP_episode_end': closest_preceding_fp[1],
                    'closest_FP_distance_From_Episode_Start': min(distances),
                }
            )  # Add the closest distance to the list
        else:
            closest_FP_details.append(
                {
                    'true_Episode_start': true_start,
                    'true_Episode_end': true_end,
                    'Closest_FP_episode_start': None,
                    'Closest_FP_episode_end': None,
                    'closest_FP_distance_From_Episode_Start': 0,
                }
            )  # No FP episodes preceding or following the current true FOG episode

    return closest_FP_details


def fog_stats_grouping_by_duration(input_filepath, input_file_name, export_filename, export_path):
    """
    This function reads the CSV file containing the episode details and groupped those episodes into
    3 groups (short/medium/long) based on their duration and calculates statistics for each group.
    """
    # Read the CSV file into a DataFrame
    df = pd.read_csv(f'{input_filepath}/{input_file_name}')

    # Function to safely evaluate a string as a list
    def safe_literal_eval(value):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None  # or return a default value

    # Convert string representations of lists into actual integers
    df['detected_Fog_windows'] = df['detected_Fog_windows'].apply(
        lambda x: safe_literal_eval(x)[0] if safe_literal_eval(x) else None)
    df['percentages_detected_windows'] = df['percentages_detected_windows'].apply(
        lambda x: safe_literal_eval(x)[0] if safe_literal_eval(x) else None)

    # Group episodes into Small, Medium, and Large
    conditions = [
        (df['total_Fog_windows'] >= 0) & (df['total_Fog_windows'] <= 6),
        (df['total_Fog_windows'] > 6) & (df['total_Fog_windows'] <= 12),
        (df['total_Fog_windows'] > 12)
    ]
    choices = ['Small', 'Medium', 'Large']
    df['Group'] = pd.cut(df['total_Fog_windows'], bins=[-1, 5, 13, float('inf')], labels=choices)

    # Analyze each group
    results = {}
    for group in choices:  # Using 'choices' ensures we cover all groups, even if some aren't present in the data
        group_data = df[df['Group'] == group]

        # Avoid division by zero and other issues with empty groups
        if not group_data.empty:
            avg_latency = group_data['latency'].mean()
            min_latency = group_data['latency'].min()
            max_latency = group_data['latency'].max()
            mode_latency = mode(group_data[group_data['latency'] != 0]['latency'])  # Calculate mode excluding 0 values
            std_dev_latency = group_data['latency'].std()
            percent_detected_episodes = (group_data['is_detected'].mean()) * 100
            percent_detected_windows = (group_data['detected_Fog_windows'].sum() / group_data[
                'total_Fog_windows'].sum()) * 100
        else:
            avg_latency = min_latency = max_latency = percent_detected_episodes = percent_detected_windows = None
            mode_latency = std_dev_latency = None

        results[group] = {
            'Average Latency': avg_latency,
            'Standard Deviation Latency': std_dev_latency,
            'Minimum Latency': min_latency,
            'Maximum Latency': max_latency,
            'Mode Latency': mode_latency,
            'Percentage of Detected Episodes': percent_detected_episodes,
            'Percentage of Detected Windows': percent_detected_windows
        }

    # Convert the results dictionary into a DataFrame
    results_df = pd.DataFrame.from_dict(results, orient='index')
    results_df.reset_index(inplace=True)
    results_df.rename(columns={'index': 'Group'}, inplace=True)

    export_CSV(results_df, export_filename, export_path)


def analyze_false_fog_alarms(input_filepath, input_file_name, export_filename, export_path):
    # Load the CSV data into a DataFrame
    df = pd.read_csv(f'{input_filepath}/{input_file_name}')

    # Perform the analysis
    # Calculate the total average distance to the previous and next true FOG episodes
    total_avg_distance_previous = df['distance_to_previous'].mean()
    total_avg_distance_next = df['distance_to_next'].mean()

    # Calculate standard deviation for the distances
    std_distance_previous = df['distance_to_previous'].std()
    std_distance_next = df['distance_to_next'].std()

    # Find the maximum occurrence (mode) of the 'closest_to' column
    max_occurrence_closest_to = df['closest_to'].mode()[0] if not df['closest_to'].mode().empty else None

    # Find the most common non-zero distances to the previous and next FOG episodes
    non_zero_previous = df['distance_to_previous'][df['distance_to_previous'] != 0]
    max_occurrence_distance_previous = non_zero_previous.mode()[0] if not non_zero_previous.mode().empty else None

    non_zero_next = df['distance_to_next'][df['distance_to_next'] != 0]
    max_occurrence_distance_next = non_zero_next.mode()[0] if not non_zero_next.mode().empty else None

    # Compile the results into a new DataFrame
    analysis_results = pd.DataFrame({
        'Avg Distance to Previous': [total_avg_distance_previous],
        'Avg Distance to Next': [total_avg_distance_next],
        'Std Deviation to Previous': [std_distance_previous],
        'Std Deviation to Next': [std_distance_next],
        'Common Closest To (Mode)': [max_occurrence_closest_to],
        'Common Distance to Previous (Mode)': [max_occurrence_distance_previous],
        'Common Distance to Next (Mode)': [max_occurrence_distance_next]

    })

    export_CSV(analysis_results, export_filename, export_path)


def get_model_predictions(model_path, x_test):
    """
    This function generates predictions from a given model for the input test data
    Args:
    model: trained model
    x_test: test data
    Returns:
    y_pred: predicted labels
    """
    model = tf.keras.models.load_model(model_path, custom_objects={'AUC': tf.keras.metrics.AUC})
    y_pred = model.predict(x_test)
    y_pred = (y_pred > 0.5).astype(int)
    return y_pred


def get_torch_model_predictions(model_path, x_test):
    """
    This function generates predictions from a given model for the input test data
    Args:
    model: trained model
    x_test: test data
    Returns:
    y_pred: predicted labels
    """
    model = Supervised1D(in_channels=3)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    x_test = torch.tensor(x_test, dtype=torch.float32).permute(0, 2, 1)
    with torch.no_grad():  # Disable gradient calculation
        y_pred = model(x_test)

    y_pred = np.array(y_pred)
    y_pred = (y_pred > 0.5).astype(int)
    return y_pred


def analyze_closest_pre_false_alarms(export_path, export_csv_name, y_pred, y_test, fog_episodes):
    y_pred_ssl = y_pred

    false_fog_episodes = identify_false_fog_episodes(y_test, y_pred_ssl)
    # fog_episodes = identify_fog_episodes(y_test)
    closest_FP_details_ssl = preceding_closest_false_alarm_Distance_FromTrueFogEpisode(false_fog_episodes, fog_episodes)

    df_closest = pd.DataFrame(closest_FP_details_ssl)

    avg_distance_to_TP = df_closest['closest_FP_distance_From_Episode_Start'].mean()
    print(f'Average Distance to True Fog Episode: {avg_distance_to_TP}')
    non_zero_previous_FP = df_closest['closest_FP_distance_From_Episode_Start'][
        df_closest['closest_FP_distance_From_Episode_Start'] != 0]

    max_occuraance_distance_previous_FP = non_zero_previous_FP.mode()[
        0] if not non_zero_previous_FP.mode().empty else None
    # Count the occurrences of the mode value in the non-zero distances if it exists
    occurrences_of_mode = non_zero_previous_FP[
        non_zero_previous_FP == max_occuraance_distance_previous_FP].count() if max_occuraance_distance_previous_FP is not None else 0

    print(f"Common Distance to Previous: {max_occuraance_distance_previous_FP}, Count: {occurrences_of_mode}")
    result = pd.DataFrame({
        'Average Distance to True Fog Episode': [avg_distance_to_TP],
        'Common Distance to Previous (Mode)': [max_occuraance_distance_previous_FP],
        'Count of Mode/ Count of Common Distance to Prev.': [occurrences_of_mode]
    })

    export_CSV(result, export_csv_name, export_path)


def majority_vote_single_value(detections):
    """
    This function applies majority voting to single isolated values in the detections(y_pred) list
    :param detections:  list of detections, binary sequence (0 or 1)
    :return: smoothed_detections: list of detections after applying majority voting
    """
    fp_index = []

    # Convert the input to a numpy array for efficient processing
    detections = np.array(detections)
    # Initialize the smoothed detections with the original detections
    smoothed_detections = detections.copy()

    # Handle the edge cases (first element), check the next one
    if len(detections) > 2 and detections[0] != detections[1]:
        # Use majority vote among the first three elements
        first_three_majority = int(np.round(np.mean(detections[:3])))
        smoothed_detections[0] = first_three_majority
        if first_three_majority != detections[0]:
            fp_index.append(0)

    # Apply majority voting only to single isolated values
    for i in range(1, len(detections) - 1):  # Exclude the first and last element
        if smoothed_detections[i - 1] == detections[i + 1] and detections[i] != smoothed_detections[i - 1]:
            # Flip the current detection to match its neighbors
            smoothed_detections[i] = detections[i - 1]
            fp_index.append(i)

    # Handle the edge cases (last element), check the previous one
    if detections[len(detections) - 1] != smoothed_detections[len(detections) - 2]:
        smoothed_detections[len(detections) - 1] = smoothed_detections[len(detections) - 2]
        fp_index.append(len(detections) - 1)

    # Example usage:
    # detections = np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
    # smoothed_detections = majority_vote_single_value(detections)
    # print(smoothed_detections)  # Expected output: [0 0 0 0 0 0 1 1 1 0]

    return smoothed_detections, fp_index  # not fp--> false prediction


def applying_majority_vote_for_smoothing_prediction(y_pred, y_test, fog_episodes, environment, export_path):
    average_result = []
    y_ssl_smoothed, smoothed_fp_indices = majority_vote_single_value(y_pred)
    false_fog_episodes_ssl_smoothed = identify_false_fog_episodes(y_test, y_ssl_smoothed)

    false_fog_details_ssl_smoothed = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_ssl_smoothed,
                                                                              fog_episodes)

    percent_detected_episodes, percent_detected_windows, episode_details_ssl, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(
        y_test, y_ssl_smoothed, fog_episodes)

    average_result.append({
        'method': 'SSL (Smoothed using Majority Vote)',
        'group': environment["test_index"] + 1,
        'percent_detected_episodes': percent_detected_episodes,
        'percent_detected_windows': percent_detected_windows,
        'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
        'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
    })
    export_CSV(pd.DataFrame(average_result), f'result_ssl-smooth-G{environment["train_index"] + 1}', export_path)


def apply_activity_threshold(x_test, y_test, env_var, model_path, export_path, filename):
    results = []

    for threshold in env_var["activity_threshold_list"]:
        print(f'Applying activity threshold: {threshold}')
        model = tf.keras.models.load_model(model_path, custom_objects={'AUC': tf.keras.metrics.AUC})

        # Calculate the magnitude for each window
        # Calculate the overall magnitude for each window/frame
        magnitudes = np.linalg.norm(x_test, axis=2)

        # Identify the indices where the magnitude is less than the threshold
        low_activity_indices = np.where(magnitudes.mean(axis=1) < threshold)[0]  # Rejected Windows

        # Calculate the number of rejected windows and the rejection ratio
        num_rejected_windows = len(low_activity_indices)
        rejection_ratio = num_rejected_windows / len(x_test)

        # Filter out the low activity windows from x_test and y_test
        x_test_filtered = np.delete(x_test, low_activity_indices, axis=0)
        y_test_filtered = np.delete(y_test, low_activity_indices, axis=0)

        # Use the model to predict the labels of the filtered test set
        start_time = time.time()
        Y_pred_filtered = model.predict(x_test_filtered)
        inference_time = time.time() - start_time
        Y_pred_filtered = (Y_pred_filtered > 0.5).astype(int)

        # Calculate the sensitivity, specificity, and F1 score
        if len(confusion_matrix(y_test_filtered, Y_pred_filtered)) == 1:
            # tn, fp, fn, tp = 1, 0, 0, 1
            sensitivity = 1  # Recall
            specificity = 1
            precision = 1
            f1 = 1

        else:
            tn, fp, fn, tp = confusion_matrix(y_test_filtered, Y_pred_filtered).ravel()
            sensitivity = tp / (tp + fn)  # Recall
            specificity = tn / (tn + fp)
            precision = tp / (tp + fp)
            f1 = f1_score(y_test_filtered, Y_pred_filtered)

        fog_episodes_filtered = identify_fog_episodes(y_test_filtered)

        detected_episode_ratio, detected_window_ratio, filtered_episode_detail, sensitivity_Fog_episodes, sensitivity_Fog_windows = calculate_detection_performance(
            y_test_filtered,
            Y_pred_filtered,
            fog_episodes_filtered)

        # Compile the results
        results.append({
            'Threshold': threshold,
            'Rejected Windows': num_rejected_windows,
            'Rejection Ratio': rejection_ratio,
            'Sensitivity/Recall': sensitivity,
            'Specificity': specificity,
            'Precision': precision,
            'F1 Score': f1,
            'Test Time': inference_time,
            'Detected Episode': detected_episode_ratio,
            'Detected Window': detected_window_ratio[0],
        })
        print(f'Completed activity threshold {threshold}:\n')

    export_CSV(pd.DataFrame(results), f'G-{env_var["train_index"] + 1}_{filename}', export_path)



def apply_activity_threshold_semi_supervised(x_test, y_test, env_var, model_path, export_path, filename):
    results = []

    for threshold in env_var["activity_threshold_list"]:
        print(f'Applying activity threshold: {threshold}')
        model = Supervised1D(in_channels=3)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()

        # Calculate the magnitude for each window
        # Calculate the overall magnitude for each window/frame
        magnitudes = np.linalg.norm(x_test, axis=2)

        # Identify the indices where the magnitude is less than the threshold
        low_activity_indices = np.where(magnitudes.mean(axis=1) < threshold)[0]  # Rejected Windows

        # Calculate the number of rejected windows and the rejection ratio
        num_rejected_windows = len(low_activity_indices)
        rejection_ratio = num_rejected_windows / len(x_test)

        # Filter out the low activity windows from x_test and y_test
        x_test_filtered = np.delete(x_test, low_activity_indices, axis=0)
        y_test_filtered = np.delete(y_test, low_activity_indices, axis=0)

        x_test_filtered = torch.tensor(x_test_filtered, dtype=torch.float32).permute(0, 2, 1)
        # Use the model to predict the labels of the filtered test set
        start_time = time.time()
        with torch.no_grad():  # Disable gradient calculation
            Y_pred_filtered = model(x_test_filtered)
        inference_time = time.time() - start_time
        Y_pred_filtered = np.array(Y_pred_filtered)
        Y_pred_filtered = (Y_pred_filtered > 0.5).astype(int)

        # Calculate the sensitivity, specificity, and F1 score
        if len(confusion_matrix(y_test_filtered, Y_pred_filtered)) == 1:
            # tn, fp, fn, tp = 1, 0, 0, 1
            sensitivity = 1  # Recall
            specificity = 1
            precision = 1
            f1 = 1

        else:
            tn, fp, fn, tp = confusion_matrix(y_test_filtered, Y_pred_filtered).ravel()
            sensitivity = tp / (tp + fn)  # Recall
            specificity = tn / (tn + fp)
            precision = tp / (tp + fp)
            f1 = f1_score(y_test_filtered, Y_pred_filtered)

        fog_episodes_filtered = identify_fog_episodes(y_test_filtered)

        detected_episode_ratio, detected_window_ratio, filtered_episode_detail, sensitivity_Fog_episodes, sensitivity_Fog_windows = calculate_detection_performance(
            y_test_filtered,
            Y_pred_filtered,
            fog_episodes_filtered)

        # Compile the results
        results.append({
            'Threshold': threshold,
            'Rejected Windows': num_rejected_windows,
            'Rejection Ratio': rejection_ratio,
            'Sensitivity/Recall': sensitivity,
            'Specificity': specificity,
            'Precision': precision,
            'F1 Score': f1,
            'Test Time': inference_time,
            'Detected Episode': detected_episode_ratio,
            'Detected Window': detected_window_ratio,
        })
        print(f'Completed activity threshold {threshold}:\n')

    export_CSV(pd.DataFrame(results), f'G-{env_var["train_index"] + 1}_{filename}', export_path)

def fog_analyzer_pipeline(environment, x_test, y_test, input_episode_file_name,
                          input_false_fog_details_file_name, ssl_ft_best_model, supervised_best_model_name):
    input_filepath = environment["episodes_csv_dir"]
    export_result_path = environment["output_dir"]

    export_episode_filename = f'result_durationGroup_ssl-G{environment["train_index"] + 1}'

    export_false_fog_details_file_name = f'result_false_fog_alarm-G{environment["train_index"] + 1}'

    model_import_dir = environment["model_import_dir"]
    export_false_alarm_filename = f'result_closest_false_alarm_ssl-G{environment["train_index"] + 1}'

    ssl_model_path = f'{model_import_dir}/{ssl_ft_best_model}'
    y_pred = get_model_predictions(ssl_model_path, x_test)
    ssl_filename = f'activity_threshold_result_ssl'

    supervised_model_path = f'{model_import_dir}/{supervised_best_model_name}'
    # y_pred_supervised = get_model_predictions(supervised_model_path, x_test)
    sup_filename = f'activity_threshold_result_sup'

    fog_episodes = identify_fog_episodes(y_test)

    fog_stats_grouping_by_duration(input_filepath=input_filepath, input_file_name=input_episode_file_name,
                                   export_filename=export_episode_filename, export_path=export_result_path)
    analyze_false_fog_alarms(input_filepath=input_filepath, input_file_name=input_false_fog_details_file_name,
                             export_filename=export_false_fog_details_file_name, export_path=export_result_path)
    analyze_closest_pre_false_alarms(export_result_path, export_false_alarm_filename, y_pred, y_test, fog_episodes)

    applying_majority_vote_for_smoothing_prediction(y_pred, y_test, fog_episodes, environment, export_result_path)

    apply_activity_threshold(x_test, y_test, environment, ssl_model_path, export_result_path, ssl_filename)
    apply_activity_threshold(x_test, y_test, environment, supervised_model_path, export_result_path, sup_filename)

    print(f"\n\t===>SSL FOG Analyzer Pipeline Completed for Training Group {environment['train_index'] + 1}<===\n")


def fog_analyzer_pipeline_semi_supervised(environment, x_test, y_test, input_episode_file_name,
                                          input_false_fog_details_file_name, semiSup_best_model):
    input_filepath = environment["episodes_csv_dir"]
    export_result_path = environment["output_dir"]

    export_episode_filename = f'result_durationGroup_semiSup-G{environment["train_index"] + 1}'

    export_false_fog_details_file_name = f'result_false_fog_alarm-G{environment["train_index"] + 1}'

    model_import_dir = environment["model_import_dir"]
    export_false_alarm_filename = f'result_closest_false_alarm_semiSup-G{environment["train_index"] + 1}'

    semiSup_model_path = f'{model_import_dir}/{semiSup_best_model}'
    y_pred = get_torch_model_predictions(semiSup_model_path, x_test)
    ssl_filename = f'activity_threshold_result_semiSup'

    fog_episodes = identify_fog_episodes(y_test)

    fog_stats_grouping_by_duration(input_filepath=input_filepath, input_file_name=input_episode_file_name,
                                   export_filename=export_episode_filename, export_path=export_result_path)
    analyze_false_fog_alarms(input_filepath=input_filepath, input_file_name=input_false_fog_details_file_name,
                             export_filename=export_false_fog_details_file_name, export_path=export_result_path)
    analyze_closest_pre_false_alarms(export_result_path, export_false_alarm_filename, y_pred, y_test, fog_episodes)

    applying_majority_vote_for_smoothing_prediction(y_pred, y_test, fog_episodes, environment, export_result_path)

    apply_activity_threshold_semi_supervised(x_test, y_test, environment, semiSup_model_path, export_result_path, ssl_filename)

    print(f"\n\t===>Semi-Supervised FOG Analyzer Pipeline Completed for Training Group {environment['train_index'] + 1}<===\n")


def get_mean_teacher_model_predictions(model_path, x_test):
    """
    Get predictions from Mean Teacher model (PyTorch).
    This function loads the teacher model and makes predictions.

    Args:
        model_path: Path to the saved PyTorch model (.pt file)
        x_test: Test data (numpy array)

    Returns:
        y_pred: Binary predictions (0 or 1)
    """

    device = get_device()

    # Load model
    model = Supervised1D(in_channels=3)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model.to(device)

    # Prepare data
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32).to(device)

    # Handle shape conversion (N, L, C) -> (N, C, L)
    if x_test_tensor.shape[-1] == 3:
        x_test_tensor = x_test_tensor.permute(0, 2, 1)

    # Get predictions
    with torch.no_grad():
        y_pred_prob = model(x_test_tensor)

    # Convert to binary predictions
    y_pred = (y_pred_prob.cpu().numpy() > 0.5).astype(int)

    return y_pred


def apply_activity_threshold_mean_teacher(x_test, y_test, env_var, model_path, export_path, filename):
    """
    Apply activity threshold filtering for Mean Teacher model.
    Tests different activity thresholds and their effect on detection performance.

    Args:
        x_test: Test data
        y_test: Test labels
        env_var: Environment variables (contains activity_threshold_list)
        model_path: Path to Mean Teacher model
        export_path: Where to save results
        filename: Output filename
    """

    results = []

    print("\n" + "=" * 60)
    print("ACTIVITY THRESHOLD ANALYSIS - MEAN TEACHER")
    print("=" * 60 + "\n")

    # Get device once for all iterations
    device = get_device()
    print()

    for threshold in env_var["activity_threshold_list"]:
        print(f'Applying activity threshold: {threshold}')

        # Load model
        model = Supervised1D(in_channels=3)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        model.to(device)

        # Calculate magnitude for each window
        magnitudes = np.linalg.norm(x_test, axis=2)

        # Identify low activity indices
        low_activity_indices = np.where(magnitudes.mean(axis=1) < threshold)[0]

        # Calculate rejection metrics
        num_rejected_windows = len(low_activity_indices)
        rejection_ratio = num_rejected_windows / len(x_test)

        # Filter out low activity windows
        x_test_filtered = np.delete(x_test, low_activity_indices, axis=0)
        y_test_filtered = np.delete(y_test, low_activity_indices, axis=0)

        # Prepare tensor and predict
        x_test_tensor = torch.tensor(x_test_filtered, dtype=torch.float32).permute(0, 2, 1).to(device)

        start_time = time.time()
        with torch.no_grad():
            y_pred_filtered = model(x_test_tensor)
        inference_time = time.time() - start_time
        #
        # y_pred_filtered = np.array(y_pred_filtered)
        y_pred_filtered = y_pred_filtered.cpu().numpy()
        y_pred_filtered = (y_pred_filtered > 0.5).astype(int)

        # Calculate metrics
        if len(confusion_matrix(y_test_filtered, y_pred_filtered)) == 1:
            sensitivity = 1.0
            specificity = 1.0
            precision = 1.0
            f1 = 1.0
        else:
            tn, fp, fn, tp = confusion_matrix(y_test_filtered, y_pred_filtered).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = f1_score(y_test_filtered, y_pred_filtered)

        # Calculate episode detection performance
        fog_episodes_filtered = identify_fog_episodes(y_test_filtered)

        (detected_episode_ratio, detected_window_ratio, filtered_episode_detail,
         sensitivity_fog_episodes, sensitivity_fog_windows) = calculate_detection_performance(
            y_test_filtered, y_pred_filtered, fog_episodes_filtered
        )

        # Store results
        results.append({
            'Threshold': threshold,
            'Rejected Windows': num_rejected_windows,
            'Rejection Ratio': rejection_ratio,
            'Sensitivity/Recall': sensitivity,
            'Specificity': specificity,
            'Precision': precision,
            'F1 Score': f1,
            'Test Time': inference_time,
            'Detected Episode': detected_episode_ratio,
            'Detected Window': detected_window_ratio,
        })
        print(f'  ✓ Completed activity threshold {threshold}\n')

    # Export results
    export_CSV(pd.DataFrame(results), f'G-{env_var["train_index"] + 1}_{filename}', export_path)
    print(f"\n✓ Activity threshold results saved to: {export_path}\n")


def fog_analyzer_pipeline_mean_teacher(environment, x_test, y_test,
                                       input_episode_file_name,
                                       input_false_fog_details_file_name,
                                       mean_teacher_best_model):
    """
    Complete FoG analysis pipeline for Mean Teacher model.
    This function performs comprehensive analysis including:
    - Duration grouping
    - False alarm analysis
    - Closest false alarm analysis
    - Majority voting
    - Activity threshold effects

    Args:
        environment: Environment configuration dictionary
        x_test: Test data
        y_test: Test labels
        input_episode_file_name: Episode details CSV filename
        input_false_fog_details_file_name: False FoG details CSV filename
        mean_teacher_best_model: Mean Teacher model filename
    """
    # from fog_analyzer import (identify_fog_episodes, fog_stats_grouping_by_duration,
    #                           analyze_false_fog_alarms, analyze_closest_pre_false_alarms,
    #                           applying_majority_vote_for_smoothing_prediction)

    print("\n" + "=" * 60)
    print("MEAN TEACHER FOG ANALYZER PIPELINE")
    print("=" * 60 + "\n")

    # Setup paths
    input_filepath = environment["episodes_csv_dir"]
    export_result_path = environment["output_dir"]
    model_import_dir = environment["model_import_dir"]

    # Define output filenames
    export_episode_filename = f'result_durationGroup_meanTeacher-G{environment["train_index"] + 1}'
    export_false_fog_details_file_name = f'result_false_fog_alarm_meanTeacher-G{environment["train_index"] + 1}'
    export_false_alarm_filename = f'result_closest_false_alarm_meanTeacher-G{environment["train_index"] + 1}'
    mean_teacher_filename = f'activity_threshold_result_meanTeacher'

    # Model path
    mean_teacher_model_path = f'{model_import_dir}/{mean_teacher_best_model}'

    print(f"Configuration:")
    print(f"  Input Path: {input_filepath}")
    print(f"  Output Path: {export_result_path}")
    print(f"  Model Path: {mean_teacher_model_path}\n")

    # Step 1: Get model predictions
    print("Step 1: Getting Mean Teacher predictions...")
    y_pred = get_mean_teacher_model_predictions(mean_teacher_model_path, x_test)
    print(f"  ✓ Predictions obtained: {len(y_pred)} samples\n")

    # Step 2: Identify FoG episodes
    print("Step 2: Identifying FoG episodes...")
    fog_episodes = identify_fog_episodes(y_test)
    print(f"  ✓ Found {len(fog_episodes)} FoG episodes\n")

    # Step 3: FoG statistics grouping by duration
    print("Step 3: Analyzing FoG episode durations...")
    fog_stats_grouping_by_duration(
        input_filepath=input_filepath,
        input_file_name=input_episode_file_name,
        export_filename=export_episode_filename,
        export_path=export_result_path
    )
    print(f"  ✓ Duration analysis complete\n")

    # Step 4: Analyze false fog alarms
    print("Step 4: Analyzing false FoG alarms...")
    analyze_false_fog_alarms(
        input_filepath=input_filepath,
        input_file_name=input_false_fog_details_file_name,
        export_filename=export_false_fog_details_file_name,
        export_path=export_result_path
    )
    print(f"  ✓ False alarm analysis complete\n")

    # Step 5: Analyze closest pre-false alarms
    print("Step 5: Analyzing closest false alarms...")
    analyze_closest_pre_false_alarms(
        export_result_path,
        export_false_alarm_filename,
        y_pred,
        y_test,
        fog_episodes
    )
    print(f"  ✓ Closest false alarm analysis complete\n")

    # Step 6: Apply majority voting for smoothing
    print("Step 6: Applying majority voting for prediction smoothing...")
    applying_majority_vote_for_smoothing_prediction(
        y_pred,
        y_test,
        fog_episodes,
        environment,
        export_result_path
    )
    print(f"  ✓ Majority voting complete\n")

    # Step 7: Apply activity threshold
    print("Step 7: Analyzing activity threshold effects...")
    apply_activity_threshold_mean_teacher(
        x_test,
        y_test,
        environment,
        mean_teacher_model_path,
        export_result_path,
        mean_teacher_filename
    )
    print(f"  ✓ Activity threshold analysis complete\n")

    print("=" * 60)
    print(f"MEAN TEACHER FOG ANALYZER COMPLETED")
    print(f"Training Group: {environment['train_index'] + 1}")
    print("=" * 60 + "\n")

    print(f"All results saved to: {export_result_path}\n")

