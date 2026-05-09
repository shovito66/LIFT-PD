"""
Author: Shovito Barua Soumma
Modified to include Mean Teacher semi-supervised baseline
Date: 2024-03-12
Description: Main script with Mean Teacher integration for FoG detection
"""
import os
import warnings
import numpy as np
import data.data_loader as dl
import data.frame_manager as fm
import data.data_visualizer as dv
from data.utilities import save_numpy_array, load_numpy_array, generate_patient_group
import tensorflow as tf
import data.fog_analyzer as fa
import torch
import model.semi_supervised as sm
import model.mean_teacher as mt  # NEW: Import Mean Teacher module


def setup():
    """Initialize basic configurations"""
    warnings.filterwarnings('ignore')


def variable_initialization(test_index, diversity_option):
    sampling_rate = 64
    window_length_sec = 3
    hop_length_sec = 1.5
    reduced_hop_length_sec = 0.75

    window_length = window_length_sec * sampling_rate
    window_size = window_length
    hop_length = hop_length_sec * sampling_rate
    hop_size = hop_length
    reduced_hop_length = reduced_hop_length_sec * sampling_rate
    reduced_hop_size = reduced_hop_length
    acc_cols = ['AccV', 'AccML', 'AccAP']

    diversity_groups = ['gender', 'severity', 'age', 'random']
    patient_groups = generate_patient_group(diversity_groups[diversity_option])

    if test_index == 1:
        train_index = 0
    else:
        train_index = 1

    features_demo = ['Id', 'Subject', 'Age', 'YearsSinceDx', 'UPDRSIII_On', 'UPDRSIII_Off',
                     'NFOGQ', 'Sex_M', 'Sex_F', 'event', 'event_binary', 'Medication']

    down_sample = True

    # Training parameters
    pretext_learning_rate = 0.001
    fine_tuning_learning_rate = 0.001
    sup_learning_rate = 0.001
    pre_train_epochs = 70
    pre_train_batch_size = 64
    finetune_epochs = 40
    fine_tune_batch_size = 64
    sup_epochs = 70
    sup_batch_size = 64

    # Semi-supervised parameters
    label_rate = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    repeat_experiment_no = 3

    # NEW: Mean Teacher specific parameters
    mean_teacher_epochs = 60
    mean_teacher_batch_size = 64
    mean_teacher_ema_alpha = 0.99  # EMA decay rate (0.99 or 0.999)
    mean_teacher_consistency_weight = 1.0  # Weight for consistency loss
    mean_teacher_consistency_rampup = 10  # Rampup epochs
    mean_teacher_learning_rate = 1e-3

    option = 3  # 1: SSL vs Supervised, 2: Label Increment, 3: Mean Teacher, 4: All Methods Comparison
    load_preprocessed_data = True

    if diversity_option == 0:
        diversity_out_path = f"/diversity/gender/"
    elif diversity_option == 1:
        diversity_out_path = f"/diversity/severity/"
    elif diversity_option == 2:
        diversity_out_path = f"/diversity/age/"
    else:
        diversity_out_path = "/"

    base_path_tdcs = f"./data/dataset/tdcsfog"
    tdcs_meta_path = f"./data/dataset/tdcsfog_metadata.csv"
    root_dir = f"./data/dataset/"
    output_dir = f"./output/{diversity_out_path}"
    model_import_dir = f'./output/{diversity_out_path}/saved_models'
    episodes_csv_dir = f'./output/{diversity_out_path}/episodes_csv'

    # Create directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_import_dir, exist_ok=True)
    os.makedirs(episodes_csv_dir, exist_ok=True)

    fog_analyzer = True
    activity_threshold_list = [0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.75]

    variables = {
        'patient_groups': patient_groups,
        'features_demo': features_demo,
        'sampling_rate': sampling_rate,
        'window_length_sec': window_length_sec,
        'hop_length_sec': hop_length_sec,
        'reduced_hop_length_sec': reduced_hop_length_sec,
        'window_length': window_length,
        'window_size': window_size,
        'hop_length': hop_length,
        'hop_size': hop_size,
        'reduced_hop_length': reduced_hop_length,
        'reduced_hop_size': reduced_hop_size,
        'acc_cols': acc_cols,
        'down_sample': down_sample,
        'test_index': test_index,
        'train_index': train_index,
        'pretext_learning_rate': pretext_learning_rate,
        'fine_tuning_learning_rate': fine_tuning_learning_rate,
        'pre_train_epochs': pre_train_epochs,
        'pre_train_batch_size': pre_train_batch_size,
        'finetune_epochs': finetune_epochs,
        'fine_tune_batch_size': fine_tune_batch_size,
        'sup_epochs': sup_epochs,
        'sup_batch_size': sup_batch_size,
        'label_rate': label_rate,
        'repeat_experiment_no': repeat_experiment_no,
        'sup_learning_rate': sup_learning_rate,
        'option': option,
        'load_preprocessed_data': load_preprocessed_data,
        'base_path_tdcs': base_path_tdcs,
        'tdcs_meta_path': tdcs_meta_path,
        'root_dir': root_dir,
        'output_dir': output_dir,
        'model_import_dir': model_import_dir,
        'episodes_csv_dir': episodes_csv_dir,
        'fog_analyzer': fog_analyzer,
        'activity_threshold_list': activity_threshold_list,
        'diversity_groups': diversity_groups,
        'diversity_option': diversity_option,
        # NEW: Mean Teacher parameters
        'mean_teacher_epochs': mean_teacher_epochs,
        'mean_teacher_batch_size': mean_teacher_batch_size,
        'mean_teacher_ema_alpha': mean_teacher_ema_alpha,
        'mean_teacher_consistency_weight': mean_teacher_consistency_weight,
        'mean_teacher_consistency_rampup': mean_teacher_consistency_rampup,
        'mean_teacher_learning_rate': mean_teacher_learning_rate,
    }
    return variables


if __name__ == '__main__':
    setup()

    # Initialize environment
    environment = variable_initialization(test_index=1, diversity_option=3)

    base_path_tdcs = environment['base_path_tdcs']
    tdcs_meta_path = environment['tdcs_meta_path']
    root_dir = environment['root_dir']
    output_dir = environment['output_dir']

    diversity_groups = environment["diversity_groups"]
    diversity_option = environment["diversity_option"]

    if diversity_option != 3:
        preprocessed_data_dir = f'./data/preprocessed_data/diversity/{diversity_groups[diversity_option]}/TestGroup-{environment["test_index"] + 1}'
    else:
        preprocessed_data_dir = f'./data/preprocessed_data/TestGroup-{environment["test_index"] + 1}'

    print(f"diversity option: {diversity_option}, test_index: {environment['test_index']}")

    # ---------Frame Generating/Loading Pipeline----------
    if not environment['load_preprocessed_data']:
        print(f" uncomment this later")
        # df_tdcs_full = dl.dataloader_pipeline(base_path_tdcs, tdcs_meta_path, root_dir)
        # Generate and save frames here
    else:
        # Load preprocessed data
        x_train = load_numpy_array('x_train', preprocessed_data_dir)
        y_train_fog = load_numpy_array('y_train_fog', preprocessed_data_dir)
        x_test = load_numpy_array('x_test', preprocessed_data_dir)
        y_test = load_numpy_array('y_test', preprocessed_data_dir)

        # For testing with smaller dataset
        # test_samples = 900
        # x_train = x_train[:test_samples]
        # y_train_fog = y_train_fog[:test_samples]
        # x_test = x_test[:test_samples]
        # y_test = y_test[:test_samples]

    shuffled_train_indices = np.random.permutation(x_train.shape[0])

    fm.print_frames_info(x_train, y_train_fog, title='Training')
    fm.print_frames_info(x_test, y_test, title='Test')

    episodes_csv_export_dir = f'{output_dir}/episodes_csv'

    # ---------Choose Experiment Type----------

    if environment['option'] == 1:
        # Original: SSL vs Supervised Learning
        print("\n" + "="*60)
        print("OPTION 1: SSL vs Supervised Learning")
        print("="*60 + "\n")
        # tt.generate_total_result(x_train, y_train_fog, x_test, y_test,
        #                         shuffled_train_indices, output_dir, environment)

    elif environment['option'] == 2:
        # Original: Label Increment's effect on SSL
        print("\n" + "="*60)
        print("OPTION 2: Label Increment Effect on SSL")
        print("="*60 + "\n")
        # Your existing incremental label code
        # pretext_best_model_name = 'PT-G1-ExpNo3.keras'
        # supervised_best_model_name = 'Sup-G1-ExpNo2.keras'
        # tt.incremental_label_effect(...)

    elif environment['option'] == 3:
        # NEW: Mean Teacher Semi-Supervised Learning
        print("\n" + "="*60)
        print("OPTION 3: Mean Teacher Semi-Supervised Learning")
        print("="*60 + "\n")
        mt.run_mean_teacher_pipeline(x_train, y_train_fog, x_test, y_test,
                                    environment, output_dir)

    elif environment['option'] == 4:
        # NEW: Run all methods for comparison
        print("\n" + "="*60)
        print("OPTION 4: Complete Method Comparison")
        print("="*60 + "\n")

        print("\n>>> Running FixMatch/Pseudo-Labeling...")
        # sm.run_semi_supervised_pipeline(x_train, y_train_fog, x_test, y_test,
        #                                environment, output_dir)

        print("\n>>> Running Mean Teacher...")
        # mt.run_mean_teacher_pipeline(x_train, y_train_fog, x_test, y_test,
        #                             environment, output_dir)

        # print("\n>>> Running Supervised Baseline...")
        # tt.generate_total_result(x_train, y_train_fog, x_test, y_test,
        #                         shuffled_train_indices, output_dir, environment)

    # ---------Fog Analyzer Pipeline----------
    if environment['fog_analyzer']:
        print("\n" + "="*60)
        print("FOG ANALYZER PIPELINE")
        print("="*60 + "\n")

        # NEW: For Mean Teacher - add similar analyzer if needed
        print("\n2. Mean Teacher Analysis:")
        print("-" * 50)
        input_episode_file_name = f'meanTeacher-EpisodeDetails-G{environment["train_index"] + 1}-ExpNo1.csv'
        input_false_fog_details_file_name = f'meanTeacher-FalseFoGDetails-G{environment["train_index"] + 1}-ExpNo1.csv'
        mean_teacher_best_model_name = f'meanTeacher-Teacher-G{environment["train_index"] + 1}-ExpNo1.pt'

        fa.fog_analyzer_pipeline_mean_teacher(
            environment, x_test, y_test,
            input_episode_file_name,
            input_false_fog_details_file_name,
            mean_teacher_best_model_name
        )
        # You can reuse the same fog_analyzer_pipeline but with Mean Teacher files
        input_episode_file_name = f'meanTeacher-EpisodeDetails-G{environment["train_index"]+1}-ExpNo1.csv'
        input_false_fog_details_file_name = f'meanTeacher-FalseFoGDetails-G{environment["train_index"]+1}-ExpNo1.csv'
        mean_teacher_best_model_name = f'meanTeacher-Teacher-G{environment["train_index"]+1}-ExpNo1.pt'

        # Note: You may need to adapt fog_analyzer to work with PyTorch models
        print(f"Analyzing Mean Teacher results:")
        print(f"  Episode file: {input_episode_file_name}")
        print(f"  False FoG file: {input_false_fog_details_file_name}")
        print(f"  Model: {mean_teacher_best_model_name}")

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETED")
    print("="*60)
    print(f"\nAll results saved to: {output_dir}\n")