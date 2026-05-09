"""
Author: Shovito  Barua Soumma
email: shovito@asu.edu
Date: 2024-03-12
Description: This is the main script to run the experiments for the paper titled "Self-Supervised Learning and Opportunistic Inference for Continuous Monitoring of Freezing of Gait in Parkinson’s Disease".
"""
import os
import warnings
import numpy as np
import data.data_loader as dl
# import model.train_test as tt  # evaluation
import data.frame_manager as fm
import data.data_visualizer as dv
from data.utilities import save_numpy_array, load_numpy_array, generate_patient_group
import tensorflow as tf
import data.fog_analyzer as fa
import torch
import model.semi_supervised as sm


def setup():
    """
    the function to initialize any basic configurations, such as output configurations,
    initializing seeds for random number generations, etc.
    """
    warnings.filterwarnings('ignore')
    # fix seed
    # seed_value = 42
    # np.random.seed(seed_value)
    # tf.random.set_seed(seed_value)


def variable_initialization(test_index, diversity_option):
    sampling_rate = 64  # Lab dataset Hz
    window_length_sec = 3  # second window
    hop_length_sec = 1.5  # second hop (No of steps to move the window)
    reduced_hop_length_sec = 0.75  # second hop (No of steps to move the window)

    window_length = window_length_sec * sampling_rate
    window_size = window_length  # n time stamps
    hop_length = hop_length_sec * sampling_rate
    hop_size = hop_length
    reduced_hop_length = reduced_hop_length_sec * sampling_rate
    reduced_hop_size = reduced_hop_length
    acc_cols = ['AccV', 'AccML', 'AccAP']

    # change following line, 'diversity_option' according to group you want to test
    diversity_groups = ['gender', 'severity', 'age', 'random']
    # diversity_option = 1
    patient_groups = generate_patient_group(diversity_groups[diversity_option])
    # print(patient_groups)
    # test_index = 1  # index 1--> Test [train-test both are Balanced]
    if test_index == 1:
        train_index = 0
    else:
        train_index = 1

    features_demo = ['Id', 'Subject', 'Age', 'YearsSinceDx', 'UPDRSIII_On', 'UPDRSIII_Off',
                     'NFOGQ', 'Sex_M', 'Sex_F', 'event', 'event_binary', 'Medication']

    down_sample = True  # Down sample the data into a lower rate for faster processing and less memory usage

    pretext_learning_rate = 0.001
    fine_tuning_learning_rate = 0.001
    sup_learning_rate = 0.001
    pre_train_epochs = 70
    pre_train_batch_size = 64
    finetune_epochs = 40
    fine_tune_batch_size = 64
    sup_epochs = 70
    sup_batch_size = 64

    label_rate = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    repeat_experiment_no = 3
    option = 1  # 1: SSL vs Supervised Learning, 2: Label Increment's effect on SSL (See the main method below for details, result generation is decided based on it)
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

    # create directory if doesnot exist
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
        'diversity_option': diversity_option
    }
    return variables


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    setup()
    # for diversity_index in range(3):
    #     for test_option in range(2):
    #         print(f"<===>diversity : {diversity_index}, test option : {test_option}<===>\n =========================================\n\n")
    environment = variable_initialization(test_index=0, diversity_option=3)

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
    if not environment['load_preprocessed_data']:  # False
        df_tdcs_full = dl.dataloader_pipeline(base_path_tdcs, tdcs_meta_path, root_dir)

        # (x_train, y_train_fog, x_test, y_test,
        #  shuffled_train_indices, shuffled_test_indices) = fm.frame_generating_pipeline(df_tdcs_full,
        #                                                                                env_vars=environment)
        # print(x_train.shape)
        # sample = x_train[0]
        # print(sample.shape)
        # print(sample)
        # # Save the preprocessed data
        # save_numpy_array(x_train, 'x_train', preprocessed_data_dir)
        # save_numpy_array(y_train_fog, 'y_train_fog', preprocessed_data_dir)
        # save_numpy_array(x_test, 'x_test', preprocessed_data_dir)
        # save_numpy_array(y_test, 'y_test', preprocessed_data_dir)

    else:
        x_train = load_numpy_array('x_train', preprocessed_data_dir)
        y_train_fog = load_numpy_array('y_train_fog', preprocessed_data_dir)
        x_test = load_numpy_array('x_test', preprocessed_data_dir)
        y_test = load_numpy_array('y_test', preprocessed_data_dir)

        # # extract only 900 samples from train and test data
        # -------This part is just for testing purpose, Comment out/remove this part for full training and testing-------
        # or if you have memory issues, you can use this part to test the code for a smaller dataset
        test_samples = 900
        x_train = x_train[:test_samples]
        y_train_fog = y_train_fog[:test_samples]
        x_test = x_test[:test_samples]
        y_test = y_test[:test_samples]
        # ------------------------------------------------------------------------------------------------------------------

    shuffled_train_indices = np.random.permutation(x_train.shape[0])

    fm.print_frames_info(x_train, y_train_fog, title='Training')
    fm.print_frames_info(x_test, y_test, title='Test')

    episodes_csv_export_dir = f'{output_dir}/episodes_csv'
    exp_no = 1
    for exp_no in range(3):
        sm.run_semi_supervised_pipeline(x_train, y_train_fog, x_test, y_test, results_group_SSL, average_result, environment,
                                        exp_no, output_dir)

    sm.run_semi_supervised_pipeline(x_train, y_train_fog, x_test, y_test,
                                    environment, output_dir)

    if environment['option'] == 1:
        # ---------Model Training & Result Generation Pipeline----------
        # step -1 : SSL vs Supervised Learning
        tt.generate_total_result(x_train, y_train_fog, x_test, y_test, shuffled_train_indices, output_dir, environment)
    else:
        # step -2 : Label Increment's effect on SSL
        """
        * to run this part, you need to have the best pretext model from the previous step, and the model should be saved in the 'output/saved_models' directory
        * you need to provide the best pretext model's name in the 'pretext_best_model_name' variable and the code will load it from the 'output/saved_models' directory
        """
        pretext_best_model_name = 'PT-G1-ExpNo3.keras'
        supervised_best_model_name = 'Sup-G1-ExpNo2.keras'
        model_import_dir = './output/saved_models'
    
        print("\t=====>>>Executing Label Increment's effect on SSL<<<=====")
    
        tt.incremental_label_effect(x_train, y_train_fog, x_test, y_test,
                                    shuffled_train_indices, environment, model_import_dir, output_dir,
                                    pretext_best_model_name, supervised_best_model_name)
    
    if environment['fog_analyzer']:
        """
        * to run this pipeline you have to run the option==1 and option==2 both of them individually first,
        * then by analyzing the data select the best model from the N no experiments.
        * Finally provide the following files for the best model to analyze the False FoG/Alarm details,
            & also it will generate the different plots into the 'output/figures' directory
        """
        input_episode_file_name = f'semiSup-EpisodeDetails_G2-expNo2.csv'
        input_false_fog_details_file_name = f'semiSup-FalseFoGDetails-G2-expNo_2.csv'
        ssl_ft_best_model_name = 'semi-G2-ExpNo2.pt'

        # ---------Fog Analyzer Pipeline----------
        fa.fog_analyzer_pipeline_semi_supervised(environment, x_test, y_test, input_episode_file_name,
                                                 input_false_fog_details_file_name, ssl_ft_best_model_name)

        # # ---------Data Visualization Pipeline----------
        # dv.data_visualizer_pipeline(environment, x_test, y_test,
        #                             ssl_ft_best_model_name, supervised_best_model_name)
