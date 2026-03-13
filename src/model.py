import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
import joblib

def train_xgboost(matrix_path):
    print("Loading data")
    df = pd.read_csv(matrix_path)
    
    # Training on deep past and validating on recent past
    train_df = df[df['Season'] < 2024].copy()
    validate_df = df[df['Season'] == 2024].copy()
    
    # Defining features and targets while dropping ids and metadata
    drop_cols = ['Season', 'Team_1', 'Team_2', 'Target', 'DayNum']
    
    X_train = train_df.drop(columns=drop_cols)
    Y_train = train_df['Target']
    
    # FIX: Define the validation features and targets
    X_val = validate_df.drop(columns=drop_cols)
    Y_val = validate_df['Target']
    
    # The main engine
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        device='cuda',
        tree_method='hist', # highly optimised binning for tabular data
        early_stopping_rounds=50 # like a rev limiter of car
    )
    
    # Now model fitting code
    model.fit(
        X_train, Y_train,
        eval_set=[(X_val, Y_val)], # FIX: matched variable names
        verbose=100 # to print an update every 100 trees 
    )
    
    # Predicting probability with loss functions
    val_preds = model.predict_proba(X_val)[:, 1]
    loss = log_loss(Y_val, val_preds)
    print(f"Log loss is: {loss:.4f}") # FIX: added the 'f'
    
    # Saving the model
    joblib.dump(model, 'models/xgb_engine.pkl') # FIX: changed to .pkl
    return model

if __name__ == "__main__":
    train_xgboost("data/processed/training_matrix.csv") # FIX: matched function name