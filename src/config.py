# config.py - The Central Nervous System

import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Data paths
TRAIN_MATRIX_PATH = os.path.join(DATA_DIR, 'processed', 'training_matrix.csv')
STATS_2026_PATH = os.path.join(DATA_DIR, 'processed', 'team_stats_2026.csv')
SAMPLE_SUBMISSION_PATH = os.path.join(DATA_DIR, 'raw', 'SampleSubmission2026.csv')

# Model path
XGB_MODEL_PATH = os.path.join(MODEL_DIR, 'xgb_engine.pkl')
FINAL_SUBMISSION_PATH = os.path.join(BASE_DIR, 'submission.csv')