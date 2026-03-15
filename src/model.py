import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
import joblib
import os

def train_xgboost(matrix_path):
    print("Loading data...")
    df = pd.read_csv(matrix_path)
    
    # FIX: Dynamically find the most recent year in the data for validation.
    # This prevents the "0 samples" error if 2024 isn't explicitly in the file yet.
    latest_season = df['Season'].max()
    train_df = df[df['Season'] < latest_season].copy()
    validate_df = df[df['Season'] == latest_season].copy()
    
    print(f"Training on seasons up to {latest_season-1} ({len(train_df)} rows)")
    print(f"Validating on season {latest_season} ({len(validate_df)} rows)")
    
    drop_cols = ['Season', 'Team_1', 'Team_2', 'Target', 'DayNum']
    
    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    Y_train = train_df['Target'].astype(int)
    
    X_val = validate_df.drop(columns=[c for c in drop_cols if c in validate_df.columns])
    Y_val = validate_df['Target'].astype(int)
    
    X_train = X_train.astype(float)
    X_val = X_val.astype(float)
    
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        device='cuda', # Spooling up the RTX 4050
        tree_method='hist',
        early_stopping_rounds=50
    )
    
    print("Training XGBoost...")
    model.fit(X_train, Y_train, eval_set=[(X_val, Y_val)], verbose=100)
    
    val_preds = model.predict_proba(X_val)[:, 1]
    loss = log_loss(Y_val, val_preds)
    print(f"Final Log loss is: {loss:.4f}")
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, 'models/xgb_engine.pkl')
    print("Model saved to models/xgb_engine.pkl")
    return model

if __name__ == "__main__":
    train_xgboost("data/processed/training_matrix.csv")