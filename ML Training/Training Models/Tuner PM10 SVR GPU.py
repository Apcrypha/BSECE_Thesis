import csv
import json
import math
import time
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
from cuml.svm import SVR


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "Dataset" / "PM10_Basic.csv"
TEST_PATH = ROOT_DIR / "Dataset" / "PM10_Meta.csv"
RESULTS_DIR = ROOT_DIR / "CSV_Results" / "PM10_SVR_GPU_Tuning"
FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "PM10(KCl)",
    "PM10(Smoke)",
    "PM2.5(KCl)",
    "PM2.5(Smoke)",
    "PM1(KCl)",
    "PM1(Smoke)",
]
TARGET_COLUMN = "BAM_PM10"
CV_FOLDS = 5
MAX_ITER = 100_000
TOLERANCE = 1e-3
GPU_DTYPE = cp.float32


KERNEL_GRIDS = {
    "linear": {
        "C": [
            0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,
            0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1,
            1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10,
            10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 
            20.5, 21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 29.5, 30, 
            30.5, 31, 31.5, 32, 32.5, 33, 33.5, 34, 34.5, 35, 35.5, 36, 36.5, 37, 37.5, 38, 38.5, 39, 39.5, 40, 
            40.5, 41, 41.5, 42, 42.5, 43, 43.5, 44, 44.5, 45, 45.5, 46, 46.5, 47, 47.5, 48, 48.5, 49, 49.5, 50, 
            50.5, 51, 51.5, 52, 52.5, 53, 53.5, 54, 54.5, 55, 55.5, 56, 56.5, 57, 57.5, 58, 58.5, 59, 59.5, 60,
            60.5, 61, 61.5, 62, 62.5, 63, 63.5, 64, 64.5, 65, 65.5, 66, 66.5, 67, 67.5, 68, 68.5, 69, 69.5, 70, 
            70.5, 71, 71.5, 72, 72.5, 73, 73.5, 74, 74.5, 75, 75.5, 76, 76.5, 77, 77.5, 78, 78.5, 79, 79.5, 80, 
            80.5, 81, 81.5, 82, 82.5, 83, 83.5, 84, 84.5, 85, 85.5, 86, 86.5, 87, 87.5, 88, 88.5, 89, 89.5, 90, 
            90.5, 91, 91.5, 92, 92.5, 93, 93.5, 94, 94.5, 95, 95.5, 96, 96.5, 97, 97.5, 98, 98.5, 99, 99.5, 100
        ],
        "epsilon": [
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
    },
    "rbf": {
        "C": [
            0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,
            0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1,
            1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10,
            10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 
            20.5, 21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 29.5, 30, 
            30.5, 31, 31.5, 32, 32.5, 33, 33.5, 34, 34.5, 35, 35.5, 36, 36.5, 37, 37.5, 38, 38.5, 39, 39.5, 40, 
            40.5, 41, 41.5, 42, 42.5, 43, 43.5, 44, 44.5, 45, 45.5, 46, 46.5, 47, 47.5, 48, 48.5, 49, 49.5, 50, 
            50.5, 51, 51.5, 52, 52.5, 53, 53.5, 54, 54.5, 55, 55.5, 56, 56.5, 57, 57.5, 58, 58.5, 59, 59.5, 60,
            60.5, 61, 61.5, 62, 62.5, 63, 63.5, 64, 64.5, 65, 65.5, 66, 66.5, 67, 67.5, 68, 68.5, 69, 69.5, 70, 
            70.5, 71, 71.5, 72, 72.5, 73, 73.5, 74, 74.5, 75, 75.5, 76, 76.5, 77, 77.5, 78, 78.5, 79, 79.5, 80, 
            80.5, 81, 81.5, 82, 82.5, 83, 83.5, 84, 84.5, 85, 85.5, 86, 86.5, 87, 87.5, 88, 88.5, 89, 89.5, 90, 
            90.5, 91, 91.5, 92, 92.5, 93, 93.5, 94, 94.5, 95, 95.5, 96, 96.5, 97, 97.5, 98, 98.5, 99, 99.5, 100
        ],
        "gamma": [
            "scale", "auto",             
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
        "epsilon": [
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
    },
    "poly": {
        "degree": [2, 3, 4],
        "C": [
            0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,
            0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1,
            1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10,
            10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 
            20.5, 21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 29.5, 30, 
            30.5, 31, 31.5, 32, 32.5, 33, 33.5, 34, 34.5, 35, 35.5, 36, 36.5, 37, 37.5, 38, 38.5, 39, 39.5, 40, 
            40.5, 41, 41.5, 42, 42.5, 43, 43.5, 44, 44.5, 45, 45.5, 46, 46.5, 47, 47.5, 48, 48.5, 49, 49.5, 50, 
            50.5, 51, 51.5, 52, 52.5, 53, 53.5, 54, 54.5, 55, 55.5, 56, 56.5, 57, 57.5, 58, 58.5, 59, 59.5, 60,
            60.5, 61, 61.5, 62, 62.5, 63, 63.5, 64, 64.5, 65, 65.5, 66, 66.5, 67, 67.5, 68, 68.5, 69, 69.5, 70, 
            70.5, 71, 71.5, 72, 72.5, 73, 73.5, 74, 74.5, 75, 75.5, 76, 76.5, 77, 77.5, 78, 78.5, 79, 79.5, 80, 
            80.5, 81, 81.5, 82, 82.5, 83, 83.5, 84, 84.5, 85, 85.5, 86, 86.5, 87, 87.5, 88, 88.5, 89, 89.5, 90, 
            90.5, 91, 91.5, 92, 92.5, 93, 93.5, 94, 94.5, 95, 95.5, 96, 96.5, 97, 97.5, 98, 98.5, 99, 99.5, 100
        ],
        "gamma": [
            "scale", "auto", 
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
        "coef0": [
            0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
            ],
        "epsilon": [            
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5],
    },
    "sigmoid": {
        "C": [            
            0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01,
            0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1,
            1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10,
            10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 
            20.5, 21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5, 28, 28.5, 29, 29.5, 30, 
            30.5, 31, 31.5, 32, 32.5, 33, 33.5, 34, 34.5, 35, 35.5, 36, 36.5, 37, 37.5, 38, 38.5, 39, 39.5, 40, 
            40.5, 41, 41.5, 42, 42.5, 43, 43.5, 44, 44.5, 45, 45.5, 46, 46.5, 47, 47.5, 48, 48.5, 49, 49.5, 50, 
            50.5, 51, 51.5, 52, 52.5, 53, 53.5, 54, 54.5, 55, 55.5, 56, 56.5, 57, 57.5, 58, 58.5, 59, 59.5, 60,
            60.5, 61, 61.5, 62, 62.5, 63, 63.5, 64, 64.5, 65, 65.5, 66, 66.5, 67, 67.5, 68, 68.5, 69, 69.5, 70, 
            70.5, 71, 71.5, 72, 72.5, 73, 73.5, 74, 74.5, 75, 75.5, 76, 76.5, 77, 77.5, 78, 78.5, 79, 79.5, 80, 
            80.5, 81, 81.5, 82, 82.5, 83, 83.5, 84, 84.5, 85, 85.5, 86, 86.5, 87, 87.5, 88, 88.5, 89, 89.5, 90, 
            90.5, 91, 91.5, 92, 92.5, 93, 93.5, 94, 94.5, 95, 95.5, 96, 96.5, 97, 97.5, 98, 98.5, 99, 99.5, 100
        ],
        "gamma": [
            "scale", "auto", 
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
        "coef0": [
            -5, -4.9, -4.8, -4.7, -4.6, -4.5, -4.4, -4.3, -4.2, -4.1, -4, -3.9, -3.8, -3.7, -3.6, -3.5, -3.4, -3.3, -3.2, -3.1,
            -3, -2.9, -2.8, -2.7, -2.6, -2.5, -2.4, -2.3, -2.2, -2.1, -2, -1.9, -1.8, -1.7, -1.6, -1.5, -1.4, -1.3, -1.2, -1.1,
            -1, -0.95, -0.9, -0.85, -0.8, -0.75, -0.7, -0.65, -0.6, -0.55, -0.5, -0.45, -0.4, -0.35, -0.3, -0.25, -0.2, -0.15,
            -0.1, -0.095, -0.09, -0.085, -0.08, -0.075, -0.07, -0.065, -0.06, -0.055, -0.05, -0.045, -0.04, -0.035, -0.03, -0.025, -0.02, -0.015,
            -0.01, -0.0095, -0.009, -0.0085, -0.008, -0.0075, -0.007, -0.0065, -0.006, -0.0055, -0.005, -0.0045, -0.004, -0.0035, -0.003, -0.0025, -0.002, -0.0015,
            -0.001, -0.0009, -0.0008, -0.0007, -0.0006, -0.0005, -0.0004, -0.0003, -0.0002, -0.0001,
            0,
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
        ],
        "epsilon": [
            0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001,
            0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008, 0.0085, 0.009, 0.0095, 0.01,
            0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1,
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3, 
            3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5
            ],
    },
    
}

# Comment out kernels that already have a saved *_best_hyperparameters.txt file.
KERNELS_TO_TUNE = [
   # "linear",
    "rbf",
    "poly",
    "sigmoid",
]


def load_data():
    train_df = pd.read_csv(TRAIN_PATH).dropna()
    test_df = pd.read_csv(TEST_PATH).dropna()
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for path, frame in ((TRAIN_PATH, train_df), (TEST_PATH, test_df)):
        missing = [column for column in required_columns if column not in frame]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    if len(X_train) < CV_FOLDS:
        raise ValueError(
            f"Need at least {CV_FOLDS} non-empty training rows for "
            f"{CV_FOLDS}-fold cross-validation; found {len(X_train)}."
        )
    if len(X_test) == 0:
        raise ValueError("The test dataset has no non-empty rows.")
    for name, values in (
        ("training features", X_train),
        ("training target", y_train),
        ("test features", X_test),
        ("test target", y_test),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contain non-finite values.")

    return X_train, y_train, X_test, y_test


def scale_features(X_train, X_test):
    train_gpu = cp.asarray(X_train, dtype=GPU_DTYPE)
    test_gpu = cp.asarray(X_test, dtype=GPU_DTYPE)
    mean = train_gpu.mean(axis=0)
    scale = train_gpu.std(axis=0)
    scale = cp.where(scale == 0, 1.0, scale)
    return (train_gpu - mean) / scale, (test_gpu - mean) / scale


def make_kfold_indices(n_samples, n_splits):
    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    folds = []
    start = 0
    for fold_size in fold_sizes:
        stop = start + fold_size
        validation_indices = indices[start:stop]
        training_indices = np.concatenate((indices[:start], indices[stop:]))
        folds.append(
            (cp.asarray(training_indices), cp.asarray(validation_indices))
        )
        start = stop
    return folds


def make_model(kernel, parameters):
    return SVR(
        kernel=kernel,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        output_type="cupy",
        **parameters,
    )


def rmse(y_true, y_pred):
    return float(cp.sqrt(cp.mean((y_true - y_pred) ** 2)).item())


def calculate_metrics(y_true, y_pred):
    residuals = y_true - y_pred
    rmse_value = float(cp.sqrt(cp.mean(residuals**2)).item())
    mae_value = float(cp.mean(cp.abs(residuals)).item())
    total_sum_squares = cp.sum((y_true - cp.mean(y_true)) ** 2)
    r2_value = float((1 - cp.sum(residuals**2) / total_sum_squares).item())
    return {"r2": r2_value, "rmse": rmse_value, "mae": mae_value}


def parameter_combinations(grid):
    names = tuple(grid)
    for values in product(*(grid[name] for name in names)):
        yield dict(zip(names, values))


def save_hyperparameter_checkpoint(
    kernel,
    parameters,
    cv_rmse,
    candidates_evaluated,
    total_combinations,
):
    checkpoint_path = RESULTS_DIR / f"{kernel}_best_hyperparameters.txt"
    checkpoint_lines = [
        f"Kernel: {kernel}",
        "Best hyperparameters:",
        *(f"{name} = {value}" for name, value in parameters.items()),
        f"Best 5-fold CV RMSE: {cv_rmse:.8f} µg/m³",
        f"Candidates evaluated: {candidates_evaluated:,}",
        f"Total grid combinations: {total_combinations:,}",
    ]
    checkpoint_path.write_text(
        "\n".join(checkpoint_lines) + "\n",
        encoding="utf-8",
    )
    print(f"\n{kernel.upper()} checkpoint saved to: {checkpoint_path}")


def tune_kernel(kernel, grid, X_train, y_train, folds):
    total_combinations = math.prod(len(values) for values in grid.values())
    combinations = parameter_combinations(grid)
    result_path = RESULTS_DIR / f"{kernel}_exhaustive_cv_results.csv"
    best_parameters = None
    best_cv_rmse = math.inf
    started_at = time.monotonic()

    with result_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=[
                "kernel",
                "parameters",
                "fold_rmse",
                "mean_cv_rmse",
            ],
        )
        writer.writeheader()

        for candidate_number, parameters in enumerate(combinations, start=1):
            fold_scores = []
            for train_indices, validation_indices in folds:
                model = make_model(kernel, parameters)
                model.fit(
                    X_train[train_indices],
                    y_train[train_indices],
                )
                predictions = model.predict(X_train[validation_indices])
                fold_rmse = rmse(
                    y_train[validation_indices],
                    predictions,
                )
                if not math.isfinite(fold_rmse):
                    raise FloatingPointError(
                        f"{kernel} SVR produced a non-finite validation RMSE "
                        f"for parameters {parameters}."
                    )
                fold_scores.append(fold_rmse)
                del model

            mean_cv_rmse = float(np.mean(fold_scores))
            writer.writerow(
                {
                    "kernel": kernel,
                    "parameters": json.dumps(parameters, sort_keys=True),
                    "fold_rmse": json.dumps(fold_scores),
                    "mean_cv_rmse": mean_cv_rmse,
                }
            )
            if mean_cv_rmse < best_cv_rmse:
                best_cv_rmse = mean_cv_rmse
                best_parameters = parameters

            if candidate_number % 100 == 0:
                result_file.flush()

            if (
                candidate_number == 1
                or candidate_number % 100 == 0
                or candidate_number == total_combinations
            ):
                elapsed = time.monotonic() - started_at
                print(
                    f"\r{kernel.upper():7s}: {candidate_number:,}/"
                    f"{total_combinations:,} combinations | "
                    f"best CV RMSE {best_cv_rmse:.4f} | "
                    f"{elapsed / 60:.1f} min elapsed",
                    end="\n" if candidate_number == total_combinations else "",
                    flush=True,
                )

        result_file.flush()
    if best_parameters is None:
        raise RuntimeError(f"No parameter combinations were evaluated for {kernel}.")
    return (
        best_parameters,
        best_cv_rmse,
        result_path,
        total_combinations,
        total_combinations,
    )


def main():
    if not KERNELS_TO_TUNE:
        raise ValueError("KERNELS_TO_TUNE must contain at least one kernel.")
    invalid_kernels = [
        kernel for kernel in KERNELS_TO_TUNE if kernel not in KERNEL_GRIDS
    ]
    if invalid_kernels:
        raise ValueError(f"Unknown kernels in KERNELS_TO_TUNE: {invalid_kernels}")

    device_count = cp.cuda.runtime.getDeviceCount()
    if device_count < 1:
        raise RuntimeError(
            "No CUDA GPU is available. Run this script in WSL2 with the "
            "NVIDIA GPU driver and RAPIDS cuML installed."
        )

    device_id = cp.cuda.Device().id
    device_name = cp.cuda.runtime.getDeviceProperties(device_id)["name"]
    if isinstance(device_name, bytes):
        device_name = device_name.decode("utf-8")
    print(f"GPU: {device_name}")

    X_train, y_train, X_test, y_test = load_data()
    X_train_gpu, X_test_gpu = scale_features(X_train, X_test)
    y_train_gpu = cp.asarray(y_train, dtype=GPU_DTYPE)
    y_test_gpu = cp.asarray(y_test, dtype=GPU_DTYPE)
    folds = make_kfold_indices(len(y_train), CV_FOLDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    total_combinations = sum(
        math.prod(len(values) for values in grid.values())
        for kernel, grid in KERNEL_GRIDS.items()
        if kernel in KERNELS_TO_TUNE
    )
    print(
        f"Training rows: {len(y_train)} | Test rows: {len(y_test)} | "
        f"Exhaustively evaluating all {total_combinations:,} parameter "
        f"combinations ({CV_FOLDS}-fold CV; GPU dtype {GPU_DTYPE})"
    )

    best_results = {}
    best_output_path = RESULTS_DIR / "best_hyperparameters.json"
    for kernel in KERNELS_TO_TUNE:
        grid = KERNEL_GRIDS[kernel]
        total_kernel_combinations = math.prod(
            len(values) for values in grid.values()
        )
        print(
            f"\nTuning {kernel.upper()} SVR: all "
            f"{total_kernel_combinations:,} combinations"
        )
        (
            best_parameters,
            best_cv_rmse,
            result_path,
            candidates_evaluated,
            total_kernel_combinations,
        ) = tune_kernel(
            kernel, grid, X_train_gpu, y_train_gpu, folds
        )
        save_hyperparameter_checkpoint(
            kernel,
            best_parameters,
            best_cv_rmse,
            candidates_evaluated,
            total_kernel_combinations,
        )

        final_model = make_model(kernel, best_parameters)
        final_model.fit(X_train_gpu, y_train_gpu)
        test_predictions = final_model.predict(X_test_gpu)
        test_metrics = calculate_metrics(y_test_gpu, test_predictions)

        best_results[kernel] = {
            "kernel": kernel,
            **best_parameters,
            "best_5_fold_cv_rmse": best_cv_rmse,
            "candidates_evaluated": candidates_evaluated,
            "total_grid_combinations": total_kernel_combinations,
            "test_metrics": test_metrics,
            "cv_results_csv": str(result_path.relative_to(ROOT_DIR)),
        }
        best_output_path.write_text(
            json.dumps(best_results, indent=2),
            encoding="utf-8",
        )

        print(f"\nBest {kernel.upper()} parameters:")
        print(json.dumps(best_parameters, indent=2))
        print(f"Best 5-fold CV RMSE: {best_cv_rmse:.4f} µg/m³")
        print(
            "Test metrics: "
            f"R² = {test_metrics['r2']:.4f} | "
            f"RMSE = {test_metrics['rmse']:.4f} µg/m³ | "
            f"MAE = {test_metrics['mae']:.4f} µg/m³"
        )
        del final_model

    print(f"\nBest settings saved to: {best_output_path}")
    print(f"Per-combination CV scores saved under: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
