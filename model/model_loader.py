import numpy as np
import tensorflow as tf

# pip install tensorflow-metal


"""
---------SSL Model---------
"""


def build_pretext_model(input_shape):
    inputs = tf.keras.layers.Input(shape=input_shape)

    x = tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(inputs)
    # x = tf.keras.layers.MaxPooling1D(pool_size=2)(x) # add a pooling layer
    x = tf.keras.layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Conv1D(256, kernel_size=3, activation='relu', padding='same')(x)
    # ------------------------------Decoder------------------------------
    # x = tf.keras.layers.UpSampling1D(size=2)(x)
    # x = tf.keras.layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = tf.keras.layers.Conv1DTranspose(128, kernel_size=3, strides=2, activation='relu', padding='same')(x)
    x = tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
    reconstructed_signal = tf.keras.layers.Conv1D(input_shape[-1], kernel_size=3, activation='linear', padding='same')(
        x)

    model = tf.keras.models.Model(inputs, reconstructed_signal)
    return model


def build_downstream_model(input_shape, pretext_model):
    inputs = tf.keras.layers.Input(shape=input_shape)
    # Utilize the convolutional base from the pretext model, excluding its top layer
    pretrained_base = tf.keras.models.Model(pretext_model.input, pretext_model.layers[-2].output)

    # Freeze the weights of the pretrained base during the initial phase of training
    # for layer in pretrained_base.tf.keras.layers:
    #     layer.trainable = False

    x = pretrained_base(inputs)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    # flatten
    x = tf.keras.layers.Flatten()(x)
    # Additional MLP tf.keras.layers for classification
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(x)  # Binary classification

    model = tf.keras.models.Model(inputs, output)
    return model


def pretrain_ssl_masked_model(input_shape, X_train_scaled, masked_X,
                              pretext_optimizer=None, pretext_loss_fn=None,
                              pre_train_epochs=60, pre_train_batch_size=128):
    if pretext_optimizer is None:
        pretext_optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
    if pretext_loss_fn is None:
        pretext_loss_fn = tf.keras.losses.MeanSquaredError()

    pretext_model = build_pretext_model(input_shape)
    pretext_model.compile(optimizer=pretext_optimizer, loss=pretext_loss_fn)
    # Train the model
    h_pre = pretext_model.fit(masked_X, X_train_scaled, epochs=pre_train_epochs, batch_size=pre_train_batch_size)
    return pretext_model, h_pre


def fine_tune_SSL_masked_model(input_shape, pretrained_weights, X_val_pretext, Y_val_pretext,
                               downstream_optimizer=None, downstream_loss_fn=None,
                               finetune_epochs=60, fine_tune_batch_size=64):
    if downstream_optimizer is None:
        downstream_optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    if downstream_loss_fn is None:
        downstream_loss_fn = tf.keras.losses.BinaryCrossentropy()

    pretext_model = build_pretext_model(input_shape)
    pretext_model.load_weights(pretrained_weights)

    downstream_model = build_downstream_model(input_shape, pretext_model)

    pr_metric = tf.keras.metrics.AUC(curve='PR', num_thresholds=100)

    downstream_model.compile(optimizer=downstream_optimizer, loss=downstream_loss_fn,
                             metrics=[pr_metric, tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 'accuracy'])

    stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=1e-3, patience=10, verbose=0,
                                                  mode='auto',
                                                  restore_best_weights=True)

    h_down = downstream_model.fit(X_val_pretext, Y_val_pretext,
                                  epochs=finetune_epochs, batch_size=fine_tune_batch_size,
                                  validation_split=0.1,
                                  callbacks=[stop_early])

    return downstream_model, h_down


"""
---------Supervised Model ---------
Same architecture as the SSL Model
"""


def build_supervised_model(input_shape):
    inputs = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Conv1D(256, kernel_size=3, activation='relu', padding='same')(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(x)  # Binary classification

    model = tf.keras.models.Model(inputs, output)
    return model


def train_supervised_model(input_shape, X_train, Y_train, optimizer=None, loss_fn=None,
                           epochs=60, batch_size=128):
    if optimizer is None:
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    if loss_fn is None:
        loss_fn = tf.keras.losses.BinaryCrossentropy()

    model = build_supervised_model(input_shape)

    pr_metric = tf.keras.metrics.AUC(curve='PR', num_thresholds=100)
    stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=1e-3, patience=10, verbose=0,
                                                  mode='auto', restore_best_weights=True)
    # Compile the model
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=[pr_metric, tf.keras.metrics.Precision(),
                                                              tf.keras.metrics.Recall(), 'accuracy'])
    # Train the model
    history = model.fit(X_train, Y_train, validation_split=0.1, epochs=epochs,
                        batch_size=batch_size, callbacks=[stop_early])

    return model, history
