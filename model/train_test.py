import datetime
import os
import time

import numpy as np
import tensorflow as tf
from data.fog_analyzer import identify_fog_episodes, identify_false_fog_episodes, \
    calculate_FalseFoG_distances_to_true_fog, calculate_detection_performance
from data.utilities import export_CSV, mask_segment_by_axis, mask_signal, push_test_results_ssl_supervised_KGroup
from IPython.display import clear_output

from model.model_loader import pretrain_ssl_masked_model, fine_tune_SSL_masked_model, train_supervised_model, \
    build_supervised_model


def generate_total_result(X_train_scaled_orginal, Y_train_fog_org,
                          X_test_scaled_orginal, Y_test_fog_org,
                          shuffle_train_indices,
                          output_dir, env_vars, use_full_train_data=True):
    train_index = env_vars['train_index']
    repeat_experiment_no = env_vars['repeat_experiment_no']

    # rate = 0.65
    rate = 1

    mask_ratio = 0.35  # it will be only used if we randomly mask out some points
    mask_length = int(1.25 * 64)  # 1.25 second, 64 Hz down-sample HZ -->
    # it will be only used if we want to segment a part
    mask_segment = False  # masking all axis randomly

    average_result = []
    results_group_SSL = []
    results_group_supervised = []

    pre_train_epochs = env_vars['pre_train_epochs']
    pre_train_batch_size = env_vars['pre_train_batch_size']
    finetune_epochs = env_vars['finetune_epochs']
    fine_tune_batch_size = env_vars['fine_tune_batch_size']
    sup_epochs = env_vars['sup_epochs']
    sup_batch_size = env_vars['sup_batch_size']

    # ------------------Create Output Directory-------------------
    # if you did not find any directory with the name of the datestamp, then create one
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model_export_dir = f'{output_dir}/saved_models'
    episodes_csv_export_dir = f'{output_dir}/episodes_csv'

    if not os.path.exists(model_export_dir):
        os.makedirs(model_export_dir)

    if not os.path.exists(episodes_csv_export_dir):
        os.makedirs(episodes_csv_export_dir)

    for exp_no in range(repeat_experiment_no):
        X_train_scaled = X_train_scaled_orginal.copy()
        Y_train_fog = Y_train_fog_org.copy()
        X_train_scaled = X_train_scaled[shuffle_train_indices]
        Y_train_fog = Y_train_fog[shuffle_train_indices]
        X_test_scaled = X_test_scaled_orginal.copy()
        Y_test_fog = Y_test_fog_org.copy()

        fog_episodes = identify_fog_episodes(Y_test_fog)

        # ---------------Learning Rate Scheduler---------------------------
        pre_lr = env_vars['pretext_learning_rate']
        decay_rate = pre_lr / pre_train_epochs
        pretext_optimizer = tf.keras.optimizers.Adam(learning_rate=pre_lr, decay=decay_rate)
        pretext_loss_fn = tf.keras.losses.MeanSquaredError()

        sup_lr = env_vars['sup_learning_rate']
        decay_rate = sup_lr / sup_epochs
        supervised_optimizer = tf.keras.optimizers.Adam(learning_rate=sup_lr, decay=decay_rate)

        down_lr = env_vars['fine_tuning_learning_rate']
        decay_rate = down_lr / finetune_epochs
        down_optimizer = tf.keras.optimizers.Adam(learning_rate=pre_lr, decay=decay_rate)

        # ---------------------------------------------------------------------
        if mask_segment:
            masked_X, _ = mask_segment_by_axis(X_train_scaled, mask_length,
                                               all_axis=False)  # randomly select a chunk from 3/1 Axis for masking -->
        else:
            masked_X, _ = mask_signal(X_train_scaled, mask_ratio)  # random points masking from all 3 axes

        indices_Fog = np.where(Y_train_fog == 1)[0]
        indices_Normal = np.where(Y_train_fog == 0)[0]

        # select the minority class as samples

        n_fog_samples = len(indices_Fog)
        n_normal_samples = len(indices_Normal)

        if n_normal_samples < n_fog_samples:
            n_minority_samples = n_normal_samples
        else:
            n_minority_samples = n_fog_samples

        if not use_full_train_data:

            half_labelled_data = round((n_minority_samples * rate))

            # Select new labels
            selected_idx_fog = np.random.choice(indices_Fog, size=half_labelled_data, replace=False)
            selected_idx_normal = np.random.choice(indices_Normal, size=half_labelled_data, replace=False)

            # #merge both selected indices
            selected_indices = np.concatenate((selected_idx_fog, selected_idx_normal), axis=0)
            np.random.shuffle(selected_indices)

            # # Step 2: Select corresponding instances for validation at Pretext task Learning
            X_val_pretext = X_train_scaled[selected_indices]
            Y_val_pretext = Y_train_fog[selected_indices]

        else:
            X_val_pretext = X_train_scaled
            Y_val_pretext = Y_train_fog
        clear_output()

        print(f"====>>> Trial No: {exp_no + 1}")

        pretext_model_name = f'PT-G{train_index + 1}-ExpNo{exp_no + 1}.keras'
        model_dir = f'{model_export_dir}/{pretext_model_name}'
        input_shape = X_train_scaled.shape[1:]
        print(f"====>>> Pretext Training started <<<====")
        start_time = time.time()
        pretrained_model, h_pre = pretrain_ssl_masked_model(input_shape, X_train_scaled, masked_X,
                                                            pretext_optimizer, pretext_loss_fn,
                                                            pre_train_epochs=pre_train_epochs,
                                                            pre_train_batch_size=pre_train_batch_size)

        pretrain_time = time.time() - start_time
        pretrained_model.save(f'{model_dir}')
        clear_output()
        print(f"====>>> Pretext Training completed <<<====")
        pretrained_weights = model_dir

        print(f"====>>> Fine-tuning started <<<====")
        start_time = time.time()
        fine_tuned_model, h_down = fine_tune_SSL_masked_model(input_shape, pretrained_weights,
                                                              X_val_pretext, Y_val_pretext,
                                                              finetune_epochs=finetune_epochs,
                                                              fine_tune_batch_size=fine_tune_batch_size,
                                                              downstream_optimizer=down_optimizer)
        fine_tune_time = time.time() - start_time
        fine_tuned_model.save(f'{model_export_dir}/FT-G{train_index + 1}-expNo{exp_no + 1}.keras')
        clear_output()
        print(f"====>>> Fine-tuning completed <<<====")
        y_pred_ssl = push_test_results_ssl_supervised_KGroup(fine_tuned_model, X_test_scaled, Y_test_fog,
                                                             results_group_SSL, rate, train_index + 1, exp_no + 1,
                                                             pretrain_time, 0, '70-40-64-64')
        print(f"====>>> Supervised Training started <<<====")
        start_time = time.time()
        supervised_model, history = train_supervised_model(input_shape, X_val_pretext, Y_val_pretext,
                                                           epochs=sup_epochs, batch_size=sup_batch_size,
                                                           optimizer=supervised_optimizer)
        supervise_time = time.time() - start_time
        print(f"====>>> Supervised Training completed <<<====")
        supervised_model.save(f'{model_export_dir}/SUP-G{train_index + 1}-expNo{exp_no + 1}.keras')
        clear_output()
        y_pred = push_test_results_ssl_supervised_KGroup(supervised_model, X_test_scaled, Y_test_fog,
                                                         results_group_supervised, rate, train_index + 1, exp_no + 1,
                                                         supervise_time, 0, '70-64')
        percent_detected_episodes, percent_detected_windows, episode_details_ssl, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(Y_test_fog, y_pred_ssl, fog_episodes)
        false_fog_episodes_ssl = identify_false_fog_episodes(Y_test_fog, y_pred_ssl)
        false_fog_details_ssl = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_ssl, fog_episodes)
        average_result.append({
            'method': 'SSL',
            'group': train_index + 1,
            'Experiment Trial': exp_no + 1,
            'percent_detected_episodes': percent_detected_episodes,
            'percent_detected_windows': percent_detected_windows,
            'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
            'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
        })

        percent_detected_episodes, percent_detected_windows, episode_details_sup, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(Y_test_fog, y_pred, fog_episodes)
        false_fog_episodes_sup = identify_false_fog_episodes(Y_test_fog, y_pred)
        false_fog_details_sup = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_sup, fog_episodes)
        average_result.append({
            'method': 'Supervised',
            'group': train_index + 1,
            'Experiment Trial': exp_no + 1,
            'percent_detected_episodes': percent_detected_episodes,
            'percent_detected_windows': percent_detected_windows,
            'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
            'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
        }
        )

        export_CSV(false_fog_details_ssl, f'ssl-FalseFoGDetails-G{train_index + 1}-expNo_{exp_no + 1}',
                   episodes_csv_export_dir)
        export_CSV(episode_details_ssl, f'ssl-EpisodeDetails_G{train_index + 1}-expNo{exp_no + 1}',
                   episodes_csv_export_dir)
        export_CSV(false_fog_details_sup, f'Sup_FalseFoGDetails-G{train_index + 1}-expNo{exp_no + 1}',
                   episodes_csv_export_dir)
        export_CSV(episode_details_sup, f'Sup_EpisodeDetails_G{train_index + 1}-expNo{exp_no + 1}',
                   episodes_csv_export_dir)
        print(f"====>>> Trial-{exp_no + 1} is completed <<<====")

    # current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    export_CSV(results_group_SSL, f'G{train_index + 1}-result_SSL', output_dir)
    export_CSV(results_group_supervised, f'G{train_index + 1}-result_Sup', output_dir)
    export_CSV(average_result, f'G{train_index + 1}-result_episodes', output_dir)
    print(f"====>>> All {repeat_experiment_no} Trials are completed, \n\tResults are exported ====>>>")


def incremental_label_effect(X_train_scaled_orginal, Y_train_fog_org,
                             X_test_scaled_orginal, Y_test_fog_org,
                             shuffled_train_indices, env_vars, model_import_dir, output_dir,
                             pretext_best_model_name, supervised_best_model_name):
    """
    This function will test the effect of incremental label on the performance of the model
    - Incrementally adds new labels to the previously selected labels without selecting all data randomly

    :return:
    """
    label_rate = env_vars['label_rate']

    X_train_scaled = X_train_scaled_orginal.copy()
    Y_train_fog = Y_train_fog_org.copy()
    X_train_scaled = X_train_scaled[shuffled_train_indices]
    Y_train_fog = Y_train_fog[shuffled_train_indices]

    X_test_scaled = X_test_scaled_orginal.copy()
    Y_test_fog = Y_test_fog_org.copy()

    indices_Fog = np.where(Y_train_fog == 1)[0]
    indices_Normal = np.where(Y_train_fog == 0)[0]

    # ---- select the minority class as samples
    n_fog_samples = len(indices_Fog)
    n_normal_samples = len(indices_Normal)

    if n_normal_samples < n_fog_samples:
        n_minority_samples = n_normal_samples
    else:
        n_minority_samples = n_fog_samples

    ssl_results = []
    supervised_results = []
    selected_indices_all = []  # store all selected indices for the current rate from label_rate
    train_index = env_vars['train_index']
    finetune_epochs = env_vars['finetune_epochs']
    fine_tune_batch_size = env_vars['fine_tune_batch_size']
    sup_epochs = env_vars['sup_epochs']
    sup_batch_size = env_vars['sup_batch_size']

    output_dir = f'{output_dir}/label_increment'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model_export_dir = f'{output_dir}/saved_models'
    if not os.path.exists(model_export_dir):
        os.makedirs(model_export_dir)

    for rate in label_rate:
        # ---------------Learning Rate Scheduler---------------------------
        sup_lr = env_vars['sup_learning_rate']
        decay_rate = sup_lr / sup_epochs
        supervised_optimizer = tf.keras.optimizers.Adam(learning_rate=sup_lr, decay=decay_rate)

        pre_lr = env_vars['pretext_learning_rate']
        down_lr = env_vars['fine_tuning_learning_rate']
        decay_rate = down_lr / finetune_epochs
        down_optimizer = tf.keras.optimizers.Adam(learning_rate=pre_lr, decay=decay_rate)

        # ------ Load Best Pretext Model--------------
        model_path = f'{model_import_dir}/{pretext_best_model_name}'
        pretrained_weights = model_path

        # -----------Load Corresponding Supervised Model of the best pretext model--------
        sup_model_path = f'{model_import_dir}/{supervised_best_model_name}'
        # ---------------------------------------------------------------------

        total_labels_to_select = round(n_minority_samples * rate)

        # Calculate -> new labels to select based on already selected labels
        new_labels_to_select = total_labels_to_select - len(selected_indices_all)

        # Split new labels equally between classes
        half_labelled_data = round(new_labels_to_select * 0.5)

        # Update selection to exclude already selected indices
        available_indices_fog = np.setdiff1d(indices_Fog, selected_indices_all)
        available_indices_normal = np.setdiff1d(indices_Normal, selected_indices_all)

        # Select new labels
        selected_idx_fog = np.random.choice(available_indices_fog, size=half_labelled_data, replace=False)
        selected_idx_normal = np.random.choice(available_indices_normal, size=half_labelled_data, replace=False)
        # #merge both selected indices
        selected_indices = np.concatenate((selected_idx_fog, selected_idx_normal), axis=0)
        np.random.shuffle(selected_indices)

        # Incrementally add new labels to the previously selected labels
        selected_indices_all.extend(selected_indices)

        # Use cumulative selected indices for training
        X_val_pretext = X_train_scaled[selected_indices_all]
        Y_val_pretext = Y_train_fog[selected_indices_all]

        input_shape = X_train_scaled.shape[1:]

        # ------------------Pretext SSL Model------------------
        print(f"====>>> Label Rate: {rate}, Fine-tuning started <<<====")
        start_time = time.time()
        # use these labelled data for finetunining SSL
        fine_tuned_model, h_down = fine_tune_SSL_masked_model(input_shape, pretrained_weights,
                                                              X_val_pretext, Y_val_pretext,
                                                              finetune_epochs=finetune_epochs,
                                                              fine_tune_batch_size=fine_tune_batch_size,
                                                              downstream_optimizer=down_optimizer)
        fine_tuned_time = time.time() - start_time
        fine_tuned_model.save(f'{model_export_dir}/FT_LI_G{train_index + 1}_rate-{rate}.keras')
        print(f"====>>> Label Rate: {rate}, Fine-tuning completed <<<====")

        # ------------------Supervised Model------------------
        # use same labelled data for Supervised Model also
        supervised_model = build_supervised_model(input_shape)
        supervised_model.load_weights(sup_model_path)
        print(f"====>>> Label Rate: {rate}, Supervised Training started <<<====")
        start_time = time.time()
        supervised_model, history = train_supervised_model(input_shape, X_val_pretext, Y_val_pretext,
                                                           epochs=sup_epochs, batch_size=sup_batch_size,
                                                           optimizer=supervised_optimizer)
        supervise_time = time.time() - start_time
        supervised_model.save(f'{model_export_dir}/Sup_LI_G{train_index + 1}_rate-{rate}.keras')

        y_pred_ssl = push_test_results_ssl_supervised_KGroup(fine_tuned_model, X_test_scaled, Y_test_fog, ssl_results,
                                                             rate, train_index + 1, -999,
                                                             -999, fine_tuned_time, '70-40-64-64')
        y_pred = push_test_results_ssl_supervised_KGroup(supervised_model, X_test_scaled, Y_test_fog,
                                                         supervised_results,
                                                         rate, train_index + 1, -999,
                                                         supervise_time, -999, '70-64')
        clear_output()
        print(f"====>>> Label Rate: {rate} is completed <<<====")

    export_CSV(ssl_results, f'ssl_inc_label_G{train_index + 1}', output_dir)
    export_CSV(supervised_results, f'super_inc_label_G{train_index + 1}', output_dir)
    print(f"====>>> All Label Incremental Experiments are completed <<<====")
