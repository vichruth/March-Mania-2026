import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
import joblib
# defining xgboost 
def train_xgboost(matrix_path):
    print("Loading data")
    df = pd.read_csv(matrix_path)
    # training on deep past and validating on recent past
    train_df= df[df['Season']<2024].copy()
    validate_df=df[df['Season']==2024].copy()
    # defining features and targets while dropping ids and metadata
    drop_cols=['Season','Team_1','Team_2','Target','DayNum']
    X_train=train_df.drop(columns=drop_cols)
    Y_train=train_df['Target']
    # the main engine
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        device='cuda',
        tree_method='hist',# highly optimised binning for tabular data
        early_stopping_rounds=50# like a rev limiter of car to stoop the accuracy from getting worse 
    )