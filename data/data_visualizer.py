import os
import pandas as pd
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


# from data.fog_analyzer import get_model_predictions


def plot_activity_threshold_effect(env_var, threshold_csv_file, filepath):
    export_path = f'{env_var["output_dir"]}/figures'

    df = pd.read_csv(os.path.join(filepath, threshold_csv_file))

    plt.figure(figsize=(6, 4))
    marker_style = '.'
    plt.plot(df['Rejection Ratio'], df['Sensitivity/Recall'], label='Sensitivity/Recall', marker=marker_style)
    plt.plot(df['Rejection Ratio'], df['Specificity'], label='Specificity', marker=marker_style)
    plt.plot(df['Rejection Ratio'], df['Precision'], label='Precision', marker=marker_style)
    plt.plot(df['Rejection Ratio'], df['F1 Score'], label='F1 Score', marker=marker_style)
    plt.xlabel('Rejection Ratio')
    plt.ylabel('Metrics Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{export_path}/ssl-performance_metric_rejection_ratio-G{env_var["train_index"] + 1}.pdf')
    plt.show()

    plt.figure(figsize=(6, 4))
    marker_style = '.'
    plt.plot(df['Threshold'], df['Sensitivity/Recall'], label='Sensitivity/Recall', marker=marker_style)
    plt.plot(df['Threshold'], df['Specificity'], label='Specificity', marker=marker_style)
    plt.plot(df['Threshold'], df['Precision'], label='Precision', marker=marker_style)
    plt.plot(df['Threshold'], df['F1 Score'], label='F1 Score', marker=marker_style)
    plt.plot(df['Threshold'], df['Rejection Ratio'], label='Rejection Ratio')
    plt.xlabel('Threshold (g)')
    plt.ylabel('Metrics Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{export_path}/ssl-performance_metric_threshold-G{env_var["train_index"] + 1}.pdf')
    plt.show()


def plot_roc_curve(env_var, y_test, y_pred_prob, y_pred_prob_ssl):
    export_path = f'{env_var["output_dir"]}/figures'
    # Step 2: Compute AUC
    auc = roc_auc_score(y_test, y_pred_prob)

    # Assuming y_pred_prob contains your model's predicted probabilities for the positive class
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)

    # Step 2: Compute AUC
    auc_ssl = roc_auc_score(y_test, y_pred_prob_ssl)
    print(f"Supervised AUC: {auc}")
    print(f"SSL AUC: {auc_ssl}")

    # Assuming y_pred_prob contains your model's predicted probabilities for the positive class
    fpr_ssl, tpr_ssl, thresholds_ssl = roc_curve(y_test, y_pred_prob_ssl)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label='Supervised Model', color='blue', lw=2)
    plt.plot(fpr_ssl, tpr_ssl, label='Self-Supervised Model', color='green', lw=2)
    plt.plot([0, 1], [0, 1], color='darkorange', lw=2, linestyle='--')
    # plt.plot([0, 1], [1, 0], color='red', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(loc="lower right")
    plt.savefig(f'{export_path}/roc-G{env_var["train_index"] + 1}.pdf')
    plt.show()


def plot_model_activation_module_run_time(env_var, ssl_filename, sup_filename, filepath):
    export_path = f'{env_var["output_dir"]}/figures'

    # #import csv into dataframe
    ssl_threshold_df = pd.read_csv(os.path.join(filepath, ssl_filename))
    sup_threshold_df = pd.read_csv(os.path.join(filepath, sup_filename))

    # Load the data into a DataFrame
    df = sup_threshold_df.iloc[0:15]
    df_1 = ssl_threshold_df.iloc[0:15]

    plt.figure(figsize=(6, 3))
    # marker_1 = '^'
    # marker_2 = 'o'
    plt.plot(df['Threshold'], df['Test Time'], label='Supervised', marker='.')
    plt.plot(df_1['Threshold'], df_1['Test Time'], label='SSL', marker='.')

    # plt.xlabel('Threshold (g m/s$^{2}$)')
    plt.xlabel('Threshold (g)')
    plt.ylabel('Time (ms)')
    # plt.title('MAM Run Time Analysis')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{export_path}/mam_runtime-G{env_var["train_index"] + 1}.pdf')
    plt.show()


def plot_label_incremental_effect(env_var, ssl_filename, sup_filename, filepath):
    """
    Plots precision, recall, and accuracy from two CSV files against label data in three subfigures.
    """
    result_csv_path = f'{env_var["output_dir"]}/figures' # Export Path
    df_sup = pd.read_csv(os.path.join(filepath, sup_filename))
    df_ssl = pd.read_csv(os.path.join(filepath, ssl_filename))

    font_size = 10
    supervised_color = 'blue'
    ssl_color = 'red'

    fig, axs = plt.subplots(3, 2, figsize=(10.5, 6))

    # Precision subplot
    axs[0, 0].plot(df_sup['label_ratio'], df_sup['precision'], marker='o', linestyle='-', color=supervised_color, label='Supervised')
    axs[0, 0].plot(df_ssl['label_ratio'], df_ssl['precision'], marker='s', linestyle='--', color=ssl_color, label='SSL')
    axs[0, 0].set_ylabel('Precision', fontsize=font_size)
    axs[0, 0].legend(fontsize=font_size)
    axs[0, 0].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # Recall subplot
    axs[0, 1].plot(df_sup['label_ratio'], df_sup['recall'], marker='o', linestyle='-', color=supervised_color, label='Supervised')
    axs[0, 1].plot(df_ssl['label_ratio'], df_ssl['recall'], marker='^', linestyle='--', color=ssl_color, label='SSL')
    axs[0, 1].set_ylabel('Recall', fontsize=font_size)
    axs[0, 1].legend(fontsize=font_size)
    axs[0, 1].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # Specificity subplot
    axs[1, 0].plot(df_sup['label_ratio'], df_sup['specificity'], marker='o', linestyle='-', color=supervised_color, label='Supervised')
    axs[1, 0].plot(df_ssl['label_ratio'], df_ssl['specificity'], marker='^', linestyle='--', color=ssl_color, label='SSL')
    # axs[1, 0].plot(df_sup['label_ratio'], df_sup['specifity'], marker='o', linestyle='-', color=supervised_color, label='Supervised')
    # axs[1, 0].plot(df_ssl['label_ratio'], df_ssl['specifity'], marker='^', linestyle='--', color=ssl_color, label='SSL')
    axs[1, 0].set_ylabel('Specificity', fontsize=font_size)
    axs[1, 0].legend(fontsize=font_size)
    axs[1, 0].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # f_1 subplot
    axs[1, 1].plot(df_sup['label_ratio'], df_sup['f_1'], marker='o', linestyle='-', color=supervised_color,label='Supervised')
    axs[1, 1].plot(df_ssl['label_ratio'], df_ssl['f_1'], marker='^', linestyle='--', color=ssl_color, label='SSL')
    axs[1, 1].set_ylabel('F1 Score', fontsize=font_size)
    axs[1, 1].legend(fontsize=font_size)
    axs[1, 1].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # accuracy
    axs[2, 0].plot(df_sup['label_ratio'], df_sup['accuracy'], marker='o', linestyle='-', color=supervised_color,
                   label='Supervised')
    axs[2, 0].plot(df_ssl['label_ratio'], df_ssl['accuracy'], marker='^', linestyle='--', color=ssl_color, label='SSL')
    # axs[3, 0].set_title('Accuracy Comparison', fontsize=16)
    axs[2, 0].set_xlabel('Label Ratio', fontsize=font_size)
    axs[2, 0].set_ylabel('Accuracy', fontsize=font_size)
    axs[2, 0].legend(fontsize=font_size)
    axs[2, 0].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # loss subplot
    axs[2, 1].plot(df_sup['label_ratio'], df_sup['loss'], marker='o', linestyle='-', color=supervised_color,
                   label='loss Supervised')
    axs[2, 1].plot(df_ssl['label_ratio'], df_ssl['loss'], marker='^', linestyle='--', color=ssl_color, label='loss SSL')
    # axs[3, 1].set_title('loss Comparison', fontsize=16)
    axs[2, 1].set_xlabel('Label Ratio', fontsize=font_size)
    axs[2, 1].set_ylabel('loss', fontsize=font_size)
    axs[2, 1].legend(fontsize=font_size)
    axs[2, 1].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

    # if title:
    #     plt.suptitle(title, fontsize=16)
    # else:
    #     plt.suptitle(f'Group-{group_to_plot} SSL vs Supervised Learning', fontsize=18)

    plt.tight_layout(rect=[0, 0, 1, 1])

    save_path = os.path.join(result_csv_path, f"label_increment-G{env_var['train_index'] + 1}.pdf")
    plt.savefig(save_path)

    # Show plot
    plt.show()


# trial_to_plot = 3
# title = f'Trial-{trial_to_plot} SSL vs Supervised Learning'
#
# dir_list = [
#     f"/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/multimodal-Parkinson-data-processing/SSL_result/MDS/MixTrain/SSL/Pure XYZ (remove Mean Value)/label_ratio/trial-{trial_to_plot}/1",
#     f"ssl_inc_label.csv",
#     f"super_inc_label.csv"]
#
# plot_metrics_from_two_csvs(group_to_plot=trial_to_plot, is_dircetory=True, dir_list=dir_list, title=title)

def data_visualizer_pipeline(environment, x_test, y_test, ssl_ft_best_model, sup_ft_best_model):
    model_import_dir = environment["model_import_dir"]
    ssl_model_path = f'{model_import_dir}/{ssl_ft_best_model}'
    sup_model_path = f'{model_import_dir}/{sup_ft_best_model}'

    ssl_threshold_csv_file = f'G-{environment["train_index"] + 1}_activity_threshold_result_ssl.csv'
    sup_threshold_csv_file = f'G-{environment["train_index"] + 1}_activity_threshold_result_sup.csv'

    ssl_model = tf.keras.models.load_model(ssl_model_path, custom_objects={'AUC': tf.keras.metrics.AUC})
    y_pred_ssl = ssl_model.predict(x_test)
    if y_pred_ssl.shape[1] > 1:
        y_pred_ssl = y_pred_ssl[:, 1]  # Select probabilities for the positive class

    sup_model = tf.keras.models.load_model(sup_model_path, custom_objects={'AUC': tf.keras.metrics.AUC})
    y_pred_sup = sup_model.predict(x_test)
    if y_pred_sup.shape[1] > 1:
        y_pred_sup = y_pred_sup[:, 1]

    plot_activity_threshold_effect(environment, ssl_threshold_csv_file, filepath=environment['output_dir'])
    plot_roc_curve(environment, y_test, y_pred_sup, y_pred_ssl)
    plot_model_activation_module_run_time(environment, ssl_threshold_csv_file, sup_threshold_csv_file,
                                          filepath=environment['output_dir'])

    li_filepath = f'{environment["output_dir"]}/label_increment'
    li_ssl_filename = f'ssl_inc_label_G{environment["train_index"] + 1}.csv'
    li_sup_filename = f'super_inc_label_G{environment["train_index"] + 1}.csv'
    plot_label_incremental_effect(environment, li_ssl_filename, li_sup_filename,li_filepath)
