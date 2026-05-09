"""
* This file contains possible feature engineering techniques from raw data.
* But any of these features are not used in LIFT-PD paper
* You can use these to see if they can improve the performance of the model without using raw data
"""

import pandas as pd
import numpy as np
import pywt
from scipy.signal import find_peaks


def wavelet_features_adding(df):
    wavelet_scales = np.exp(np.arange(2, 6, 0.5))
    wavelet = 'morl'
    coeff, _ = pywt.cwt(df['AccML'], wavelet_scales, wavelet)
    for i, scale in enumerate(wavelet_scales):
        df[f'wave_{scale}'] = coeff[i]
    return df


def dataframe_feature_engineering(df, wavelet=False):
    if wavelet is True:
        df = wavelet_features_adding(df)

    return df


def statistical_features_adding(frames):
    """
    This function will add statistical features to the given data frame
    :param frames: list of data frames
    :return: list of data frames with statistical features added
    """
    acc_cols = ['AccV', 'AccML', 'AccAP']
    for frame in frames:
        for acc in acc_cols:
            frame[f'{acc}_fft'] = np.abs(np.fft.fft(frame[acc]))
            frame[f'{acc}_zcr'] = zero_crossing_rate(frame, acc)
            frame[f'{acc}_entropy'] = entropy(frame, acc)
            frame[f'{acc}_peaks_time'] = find_peaks_in_time_frame(frame, acc)
            frame[f'{acc}_peaks_freq'] = find_peaks_in_fft_frame(frame, acc)
        frame['Magnitude_fft'] = np.abs(np.fft.fft(frame['Magnitude']))
    return frames


def zero_crossing_rate(frame, column):
    return len(np.where(np.diff(np.sign(frame[column])))[0])


def entropy(frame, column):
    num_bins = int(np.sqrt(len(frame[column])))
    hist, bin_edges = np.histogram(frame[column], bins=num_bins)
    probabilities = hist / sum(hist)
    entropy = -np.sum(probabilities * np.log2(probabilities + np.finfo(float).eps))
    return entropy


def find_peaks_in_time_frame(frame, column):
    """
    This function will find the number of peaks in a given time frame
    :param frame: data frame
    :param column: column name
    :return: number of peaks
    """
    fft_frame = np.fft.fft(frame[column])
    magnitude_spectrum = np.abs(fft_frame)
    half_spectrum = magnitude_spectrum[:len(magnitude_spectrum) // 2]
    peaks_freq, _ = find_peaks(half_spectrum)
    return len(find_peaks(peaks_freq))


def find_peaks_in_fft_frame(frame, column):
    """
    This function will find the number of peaks in a given frequency frame
    :param frame: data frame
    :param column: column name
    :return: number of peaks
    """
    return len(find_peaks(np.abs(frame[column]))[0])

