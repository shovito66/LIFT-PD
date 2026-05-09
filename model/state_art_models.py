import os
import warnings
import time
import numpy as np
from keras import Input, Model
from keras.src.layers import Conv1D, Dropout, MaxPooling1D, Flatten, Concatenate, Dense, BatchNormalization
import tensorflow as tf
import data.data_loader as dl
import data.frame_manager as fm
from data.fog_analyzer import identify_fog_episodes, calculate_detection_performance, identify_false_fog_episodes, \
    calculate_FalseFoG_distances_to_true_fog
from data.utilities import save_numpy_array, load_numpy_array, push_test_results_ssl_supervised_KGroup, export_CSV, \
    apply_butter_bandpass_filter


def setup():
    """
    the function to initialize any basic configurations, such as output configurations,
    initializing seeds for random number generations, etc.
    """
    warnings.filterwarnings('ignore')
    # fix seed
    seed_value = 42
    np.random.seed(seed_value)
    tf.random.set_seed(seed_value)


def apply_filter_to_3d_array(X, sampling_rate=128, lowcut=0.5, highcut=8, order=4):
    num_windows, window_size, num_features = X.shape
    filtered_X_train = np.zeros_like(X)

    for i in range(num_windows):
        for j in range(num_features):
            filtered_X_train[i, :, j] = apply_butter_bandpass_filter(X[i, :, j], lowcut=lowcut, highcut=highcut,
                                                                     fs=sampling_rate, order=order)

    return filtered_X_train


class MultiHeadCNNModel:
    """
    A multi-head CNN model.
    Author: Luigi Borzì et al. (2023) DOI: https://doi.org/10.1016/j.artmed.2022.102459
    """

    def __init__(self, num_classes=2, test_index=1):
        setup()
        # self.input_shape = input_shape
        self.num_classes = num_classes
        self.env_vars = self.variable_initialization(test_index)

        base_path_tdcs = self.env_vars['base_path_tdcs']
        tdcs_meta_path = self.env_vars['tdcs_meta_path']
        root_dir = self.env_vars['root_dir']
        output_dir = self.env_vars['output_dir']
        preprocessed_data_dir = f'../data/preprocessed_data/multi-head-cnn/TestGroup-{self.env_vars["test_index"] + 1}'

        if not os.path.exists(preprocessed_data_dir):
            os.makedirs(preprocessed_data_dir)

        # ---------Frame Generating/Loading Pipeline----------
        if not self.env_vars['load_preprocessed_data']:
            (x_train, y_train_fog, x_test, y_test,
             shuffled_train_indices, shuffled_test_indices) = self.data_load_and_frame_generate(base_path_tdcs,
                                                                                                tdcs_meta_path,
                                                                                                root_dir,
                                                                                                preprocessed_data_dir)

        else:
            x_train = load_numpy_array('x_train', preprocessed_data_dir)
            y_train_fog = load_numpy_array('y_train_fog', preprocessed_data_dir)
            x_test = load_numpy_array('x_test', preprocessed_data_dir)
            y_test = load_numpy_array('y_test', preprocessed_data_dir)
        shuffled_train_indices = np.random.permutation(x_train.shape[0])

        fm.print_frames_info(x_train, y_train_fog, title='Training')
        fm.print_frames_info(x_test, y_test, title='Test')

        self.input_shape = x_train.shape[1:]
        self.model = self.build_model(self.input_shape, num_classes)
        self.train_model(x_train, y_train_fog, x_test, y_test, shuffled_train_indices, output_dir, self.env_vars)

    def variable_initialization(self, test_index=1):
        sampling_rate = 64  # Lab dataset Hz
        window_length_sec = 2  # second window
        hop_length_sec = 1  # second hop (No of steps to move the window)
        reduced_hop_length_sec = 0.25  # second hop (No of steps to move the window)

        window_length = window_length_sec * sampling_rate
        window_size = window_length  # n time stamps
        hop_length = hop_length_sec * sampling_rate
        hop_size = hop_length
        reduced_hop_length = reduced_hop_length_sec * sampling_rate
        reduced_hop_size = reduced_hop_length
        acc_cols = ['AccV', 'AccML', 'AccAP']

        # test_index = 1  # index 1--> Test [train-test both are Balanced]
        if test_index == 1:
            train_index = 0
        else:
            train_index = 1

        patient_groups = [
            ['4bb5d0', '2a39f8', 'c8e721', '516a67', '251738', '24a59d',
             '9f85da', '4ca9b3', '66341b', '48fd62', '7fcee9', 'bc3908', '231c3b', '220a17', '2d57c2', '54ee6e',
             'af82b2', 'b19f77', 'e39bc5', 'f686f0'],

            ['79011a', '4f13b4', '3b2b7a', 'a03db7', '93f49f', '4dc2f8',
             '4ba1d3', 'e8919c', '242a3e', 'f62eec', 'c7fee4', '312788', 'a80ae4', '5c0b8a', '31d269', '4b39ac',
             'd9312a', '2c98f7', '8db7dd', '194d1d']
        ]

        features_demo = ['Id', 'Subject', 'Age', 'YearsSinceDx', 'UPDRSIII_On', 'UPDRSIII_Off',
                         'NFOGQ', 'Sex_M', 'Sex_F', 'event', 'event_binary', 'Medication']

        down_sample = True  # Down sample the data into a lower rate for faster processing and less memory usage

        sup_learning_rate = 0.001
        sup_epochs = 120
        sup_batch_size = 256

        repeat_experiment_no = 3
        load_preprocessed_data = False

        base_path_tdcs = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/train/tdcsfog"
        tdcs_meta_path = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/tdcsfog_metadata.csv"
        root_dir = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/"
        output_dir = f"../output/state_of_art_method"

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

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
            'sup_epochs': sup_epochs,
            'sup_batch_size': sup_batch_size,
            'repeat_experiment_no': repeat_experiment_no,
            'sup_learning_rate': sup_learning_rate,
            'load_preprocessed_data': load_preprocessed_data,
            'base_path_tdcs': base_path_tdcs,
            'tdcs_meta_path': tdcs_meta_path,
            'root_dir': root_dir,
            'output_dir': output_dir,
        }
        return variables

    def data_load_and_frame_generate(self, base_path_tdcs, tdcs_meta_path, root_dir, preprocessed_data_dir):
        df_tdcs_full = dl.dataloader_pipeline(base_path_tdcs, tdcs_meta_path, root_dir)
        (x_train, y_train_fog, x_test, y_test,
         shuffled_train_indices, shuffled_test_indices) = fm.frame_generating_pipeline(df_tdcs_full,
                                                                                       env_vars=self.env_vars)

        x_train = apply_filter_to_3d_array(x_train, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5,
                                           highcut=8.0)
        x_test = apply_filter_to_3d_array(x_test, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5, highcut=8.0)
        # Save the preprocessed data
        save_numpy_array(x_train, 'x_train', preprocessed_data_dir)
        save_numpy_array(y_train_fog, 'y_train_fog', preprocessed_data_dir)
        save_numpy_array(x_test, 'x_test', preprocessed_data_dir)
        save_numpy_array(y_test, 'y_test', preprocessed_data_dir)

        return x_train, y_train_fog, x_test, y_test, shuffled_train_indices, shuffled_test_indices

    def build_model(self, input_shape, num_classes=2):
        """
        a multi-head CNN model.
        Author: Luigi Borzì et al. (2023) DOI: https://doi.org/10.1016/j.artmed.2022.102459

        Args:
        - input_shape (tuple): Shape of the input data (window size, number of features).
        - num_classes (int): Number of output classes. Default is 2 (FoG and no-FoG).

        Returns:
        - model (tf.keras.Model): Compiled multi-head CNN model.
        """
        # Input layer
        input_layer = Input(shape=input_shape)

        # Head 1
        x1 = Conv1D(filters=16, kernel_size=6, activation='relu', strides=1, padding='valid')(input_layer)
        x1 = Dropout(rate=0.5)(x1)
        x1 = MaxPooling1D(pool_size=3, strides=3)(x1)
        x1 = Conv1D(filters=16, kernel_size=3, activation='relu', strides=1, padding='valid')(x1)
        x1 = Dropout(rate=0.5)(x1)
        x1 = MaxPooling1D(pool_size=3, strides=3)(x1)
        x1 = Flatten()(x1)

        # Head 2
        x2 = Conv1D(filters=16, kernel_size=12, activation='relu', strides=1, padding='valid')(input_layer)
        x2 = Dropout(rate=0.5)(x2)
        x2 = MaxPooling1D(pool_size=3, strides=3)(x2)
        x2 = Conv1D(filters=16, kernel_size=6, activation='relu', strides=1, padding='valid')(x2)
        x2 = Dropout(rate=0.5)(x2)
        x2 = MaxPooling1D(pool_size=3, strides=3)(x2)
        x2 = Flatten()(x2)

        # Head 3
        x3 = Conv1D(filters=16, kernel_size=18, activation='relu', strides=1, padding='valid')(input_layer)
        x3 = Dropout(rate=0.5)(x3)
        x3 = MaxPooling1D(pool_size=3, strides=3)(x3)
        x3 = Conv1D(filters=16, kernel_size=9, activation='relu', strides=1, padding='valid')(x3)
        x3 = Dropout(rate=0.5)(x3)
        x3 = MaxPooling1D(pool_size=3, strides=3)(x3)
        x3 = Flatten()(x3)

        # Merge heads
        merged = Concatenate()([x1, x2, x3])

        # Dense layer
        dense = Dense(units=16, activation='relu')(merged)
        dense = Dropout(rate=0.5)(dense)

        # Output layer with regularization
        output_layer = Dense(units=num_classes, activation='softmax',
                             kernel_regularizer=tf.keras.regularizers.L2(l2=0.1))(dense)

        # Create model
        model = Model(inputs=input_layer, outputs=output_layer)

        # Compile model
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        return model

    def train_model(self, x_train, y_train_fog, x_test, y_test, shuffled_train_indices, output_dir, env_vars,
                    use_full_train_data=True):
        train_index = env_vars['train_index']
        repeat_experiment_no = env_vars['repeat_experiment_no']
        average_result = []
        results = []
        epochs = env_vars['sup_epochs']
        batch_size = env_vars['sup_batch_size']

        rate = 1.0  # 1.0 means full data, 0.5 means half data

        # batch_size = 256
        # epochs = 120
        fog_episodes = identify_fog_episodes(y_test)

        for exp_no in range(repeat_experiment_no):
            X_train_scaled = x_train.copy()
            Y_train_fog = y_train_fog.copy()
            X_train_scaled = X_train_scaled[shuffled_train_indices]
            Y_train_fog = Y_train_fog[shuffled_train_indices]
            X_test_scaled = x_test.copy()
            Y_test_fog = y_test.copy()

            n_samples, window_size, n_features = X_train_scaled.shape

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

            print(f"====>>> Trial No: {exp_no + 1}")
            print(f"====>>> MultiHead CNN training started <<<====")
            start_time = time.time()
            # model = build_multi_head_cnn_model(input_shape=input_shape, num_classes=2)
            history = self.model.fit(X_val_pretext, Y_val_pretext, batch_size=batch_size, epochs=epochs,
                                     validation_split=0.1)
            multi_head_time = time.time() - start_time
            print(f"====>>> MultiHead CNN training completed <<<====")

            y_pred_ssl = push_test_results_ssl_supervised_KGroup(self.model, X_test_scaled, Y_test_fog,
                                                                 results, rate, train_index + 1, exp_no + 1,
                                                                 multi_head_time, 0, '120-256', is_dht=False)
            percent_detected_episodes, percent_detected_windows, episode_details_ssl, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(
                Y_test_fog, y_pred_ssl, fog_episodes)
            false_fog_episodes_ssl = identify_false_fog_episodes(Y_test_fog, y_pred_ssl)
            # false_fog_details_ssl = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_ssl, fog_episodes)

            average_result.append({
                'method': 'Multi-Head',
                'group': train_index + 1,
                'Experiment Trial': exp_no + 1,
                'percent_detected_episodes': percent_detected_episodes,
                'percent_detected_windows': percent_detected_windows,
                'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
                'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
            })
            print(f"====>>> Trial-{exp_no + 1} is completed <<<====")

        export_CSV(results, f'G{train_index + 1}-result_MHCNN', output_dir)
        export_CSV(average_result, f'G{train_index + 1}-result_episodes_MHCNN', output_dir)
        print(f"====>>> All {repeat_experiment_no} Trials are completed, \n\tResults are exported ====>>>")


class DeepOneClassCNNModel:
    """
    A deep one-class Classifier CNN model.
    Author: Nader Naghavi
    """

    def __init__(self, test_index=1):
        setup()
        # self.input_shape = input_shape
        self.env_vars = self.variable_initialization(test_index)

        base_path_tdcs = self.env_vars['base_path_tdcs']
        tdcs_meta_path = self.env_vars['tdcs_meta_path']
        root_dir = self.env_vars['root_dir']
        output_dir = self.env_vars['output_dir']
        preprocessed_data_dir = f'../data/preprocessed_data/one-class-classifier/TestGroup-{self.env_vars["test_index"] + 1}'

        if not os.path.exists(preprocessed_data_dir):
            os.makedirs(preprocessed_data_dir)

        if not self.env_vars['load_preprocessed_data']:
            (x_train, y_train_fog, x_test, y_test,
             shuffled_train_indices, shuffled_test_indices) = self.data_load_and_frame_generate(base_path_tdcs,
                                                                                                tdcs_meta_path,
                                                                                                root_dir,
                                                                                                preprocessed_data_dir)
        else:
            x_train = load_numpy_array('x_train', preprocessed_data_dir)
            y_train_fog = load_numpy_array('y_train_fog', preprocessed_data_dir)
            x_test = load_numpy_array('x_test', preprocessed_data_dir)
            y_test = load_numpy_array('y_test', preprocessed_data_dir)

            # x_train = apply_filter_to_3d_array(x_train, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5,
            #                                    highcut=8)
            # x_test = apply_filter_to_3d_array(x_test, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5,
            #                                   highcut=8)
            # save_numpy_array(x_train, 'x_train', preprocessed_data_dir)
            # save_numpy_array(x_test, 'x_test', preprocessed_data_dir)

        shuffled_train_indices = np.random.permutation(x_train.shape[0])

        fm.print_frames_info(x_train, y_train_fog, title='Training')
        fm.print_frames_info(x_test, y_test, title='Test')

        self.train_model(x_train, y_train_fog, x_test, y_test, shuffled_train_indices, output_dir, self.env_vars)

    def variable_initialization(self, test_index=1):
        sampling_rate = 128  # Lab dataset Hz
        window_length_sec = 2  # second window
        hop_length_sec = 0.25  # second hop (No of steps to move the window)
        window_length = window_length_sec * sampling_rate
        window_size = window_length  # n time stamps
        hop_length = hop_length_sec * sampling_rate
        hop_size = hop_length
        acc_cols = ['AccV', 'AccML', 'AccAP']

        down_sample = False  # Down sample the data into a lower rate for faster processing and less memory usage
        sup_learning_rate = 1e-3
        fine_tune_learning_rate = 1e-4
        sup_epochs = 20
        sup_batch_size = 256
        repeat_experiment_no = 3
        load_preprocessed_data = True

        # test_index = 1  # index 1--> Test [train-test both are Balanced]
        if test_index == 1:
            train_index = 0
        else:
            train_index = 1

        patient_groups = [
            ['4bb5d0', '2a39f8', 'c8e721', '516a67', '251738', '24a59d',
             '9f85da', '4ca9b3', '66341b', '48fd62', '7fcee9', 'bc3908', '231c3b', '220a17', '2d57c2', '54ee6e',
             'af82b2', 'b19f77', 'e39bc5', 'f686f0'],

            ['79011a', '4f13b4', '3b2b7a', 'a03db7', '93f49f', '4dc2f8',
             '4ba1d3', 'e8919c', '242a3e', 'f62eec', 'c7fee4', '312788', 'a80ae4', '5c0b8a', '31d269', '4b39ac',
             'd9312a', '2c98f7', '8db7dd', '194d1d']
        ]

        features_demo = ['Id', 'Subject', 'Age', 'YearsSinceDx', 'UPDRSIII_On', 'UPDRSIII_Off',
                         'NFOGQ', 'Sex_M', 'Sex_F', 'event', 'event_binary', 'Medication']



        base_path_tdcs = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/train/tdcsfog"
        tdcs_meta_path = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/tdcsfog_metadata.csv"
        root_dir = f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/"
        output_dir = f"../output/state_of_art_method/one-class-classifier"

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        variables = {
            'patient_groups': patient_groups,
            'features_demo': features_demo,
            'sampling_rate': sampling_rate,
            'window_length_sec': window_length_sec,
            'hop_length_sec': hop_length_sec,
            'window_length': window_length,
            'window_size': window_size,
            'hop_length': hop_length,
            'hop_size': hop_size,
            'acc_cols': acc_cols,
            'down_sample': down_sample,
            'test_index': test_index,
            'train_index': train_index,
            'sup_epochs': sup_epochs,
            'sup_batch_size': sup_batch_size,
            'repeat_experiment_no': repeat_experiment_no,
            'sup_learning_rate': sup_learning_rate,
            'load_preprocessed_data': load_preprocessed_data,
            'base_path_tdcs': base_path_tdcs,
            'tdcs_meta_path': tdcs_meta_path,
            'root_dir': root_dir,
            'output_dir': output_dir,
        }
        return variables

    def data_load_and_frame_generate(self, base_path_tdcs, tdcs_meta_path, root_dir, preprocessed_data_dir):
        df_tdcs_full = dl.dataloader_pipeline(base_path_tdcs, tdcs_meta_path, root_dir)
        (x_train, y_train_fog, x_test, y_test,
         shuffled_train_indices, shuffled_test_indices) = fm.frame_generating_pipeline(df_tdcs_full,
                                                                                       env_vars=self.env_vars,
                                                                                       is_dhwt=False)
        x_train = apply_filter_to_3d_array(x_train, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5, highcut=8)
        x_test = apply_filter_to_3d_array(x_test, sampling_rate=self.env_vars['sampling_rate'], lowcut=0.5, highcut=8)

        # Save the preprocessed data
        save_numpy_array(x_train, 'x_train', preprocessed_data_dir)
        save_numpy_array(y_train_fog, 'y_train_fog', preprocessed_data_dir)
        save_numpy_array(x_test, 'x_test', preprocessed_data_dir)
        save_numpy_array(y_test, 'y_test', preprocessed_data_dir)

        return x_train, y_train_fog, x_test, y_test, shuffled_train_indices, shuffled_test_indices

    def build_model(self, input_shape):
        """
        a deep one-class Classifier CNN model.
        This is a reference used both Non FoG & FoG data.
        """
        inputs = Input(shape=input_shape)
        # First Conv Layer
        x = Conv1D(filters=32, kernel_size=8, strides=4, padding='valid', activation='relu')(inputs)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2, strides=1)(x)

        # Subsequent Conv Layers
        for filters in [40, 50, 55, 64]:
            x = Conv1D(filters, 3, strides=1, padding='valid', activation='relu')(x)
            x = BatchNormalization()(x)
            x = MaxPooling1D(pool_size=2, strides=1)(x)
            x = Dropout(0.3)(x)

        # Flatten and Fully Connected Layers
        x = Flatten()(x)
        x = Dense(100, activation='relu')(x)
        x = Dropout(0.3)(x)
        x = Dense(40, activation='relu', bias_initializer='zeros')(x)
        x = Dropout(0.3)(x)

        # Output Layer
        outputs = Dense(2, activation='softmax', bias_initializer='zeros')(x)

        model = Model(inputs, outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def fine_tune_model(self, reference_model):
        # Load pre-trained weights
        # model.load_weights('pretrained_model.keras')

        # Freeze all layers except the last four layers
        for layer in reference_model.layers[:-4]:
            layer.trainable = False

        # Compile the model with a reduced learning rate
        reference_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                                loss='sparse_categorical_crossentropy',
                                metrics=['accuracy'])

        return reference_model

    def train_model(self, x_train, y_train_fog, x_test, y_test, shuffled_train_indices, output_dir, env_vars,
                    use_full_train_data=True):
        train_index = env_vars['train_index']
        repeat_experiment_no = env_vars['repeat_experiment_no']
        average_result = []
        results = []
        epochs = env_vars['sup_epochs']
        batch_size = env_vars['sup_batch_size']

        rate = 1.0


        for exp_no in range(repeat_experiment_no):
            X_train_scaled = x_train.copy()
            Y_train_fog = y_train_fog.copy()
            X_train_scaled = X_train_scaled[shuffled_train_indices]
            Y_train_fog = Y_train_fog[shuffled_train_indices]
            X_test_scaled = x_test.copy()
            Y_test_fog = y_test.copy()

            input_shape = X_train_scaled.shape[1:]
            ref_model = self.build_model(input_shape)

            n_samples, window_size, n_features = X_train_scaled.shape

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

            # ------Fine-tuning Data Preparation
            normal_test_indices = np.where(y_test == 0)[0]
            finetune_indices = np.random.choice(normal_test_indices, size=int(0.3 * len(normal_test_indices)),
                                                replace=False)
            x_finetune = X_test_scaled[finetune_indices]
            y_finetune = Y_test_fog[finetune_indices]

            # Delete the selected indices from x_test and y_test
            x_test_ft = np.delete(X_test_scaled, finetune_indices, axis=0)
            y_test_ft = np.delete(Y_test_fog, finetune_indices, axis=0)
            # ----------------------------    ----------------------------
            fog_episodes = identify_fog_episodes(y_test_ft)
            print(f"====>>> Trial No: {exp_no + 1}")
            print(f"====>>> One Class Classifier training started <<<====")

            start_time = time.time()
            # epochs=4
            history_ref_model = ref_model.fit(X_val_pretext, Y_val_pretext, batch_size=batch_size, epochs=epochs,
                                                   validation_split=0.1)
            print(f"====>>> Ref. Model training completed <<<====")

            fine_tuned_model = self.fine_tune_model(ref_model)
            history_fine_tuned = fine_tuned_model.fit(x_finetune, y_finetune, batch_size=batch_size, epochs=int(epochs//2.5))
            one_class_time = time.time() - start_time
            print(f"====>>> FineTuning (with normal data) completed <<<====")

            y_pred_ssl = push_test_results_ssl_supervised_KGroup(fine_tuned_model, x_test_ft, y_test_ft,
                                                                 results, rate, train_index + 1, exp_no + 1,
                                                                 one_class_time, 0, '70+28-256', is_dht=False)
            percent_detected_episodes, percent_detected_windows, episode_details_ssl, sensitivity_in_totalFog_episodes, sensitivity_in_totalFog_windows = calculate_detection_performance(
                y_test_ft, y_pred_ssl, fog_episodes)
            # false_fog_episodes_ssl = identify_false_fog_episodes(Y_test_fog, y_pred_ssl)
            # false_fog_details_ssl = calculate_FalseFoG_distances_to_true_fog(false_fog_episodes_ssl, fog_episodes)

            average_result.append({
                'method': 'One-Class Classifier',
                'group': train_index + 1,
                'Experiment Trial': exp_no + 1,
                'percent_detected_episodes': percent_detected_episodes,
                'percent_detected_windows': percent_detected_windows,
                'sensitivity_in_totalFog_episodes': sensitivity_in_totalFog_episodes,
                'sensitivity_in_totalFog_windows': sensitivity_in_totalFog_windows,
            })
            print(f"====>>> Trial-{exp_no + 1} is completed <<<====")

        export_CSV(results, f'G{train_index + 1}-result_OneClass', output_dir)
        export_CSV(average_result, f'G{train_index + 1}-result_episodes_OneClass', output_dir)
        print(f"====>>> All {repeat_experiment_no} Trials are completed, \n\tResults are exported ====>>>")


if __name__ == '__main__':
    # Test the model
    # multi_head_cnn = MultiHeadCNNModel(num_classes=2, test_index=1)
    # multi_head_cnn_2 = MultiHeadCNNModel(num_classes=2, test_index=0)

    # deep_one_class_cnn = DeepOneClassCNNModel(test_index=1)
    deep_one_class_cnn_2 = DeepOneClassCNNModel(test_index=0)
