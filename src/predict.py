# predict.py - The Final Lap
import pandas as pd
import joblib
import config

def generate_predictions():
    print("Loading the AI Singam Engine (XGBoost)...")
    model = joblib.load(config.XGB_MODEL_PATH)

    # ---------------------------------------------------------
    # STEP 1: LOAD THE STARTING GRID
    # Kaggle gives us a file with all the hypothetical 2026 IDs
    # Format: 2026_1101_1102 (Year_Team1_Team2)
    # ---------------------------------------------------------
    print("Loading 2026 starting grid...")
    sub_df = pd.read_csv(config.SAMPLE_SUBMISSION_PATH)
    
    # Split the ID string to figure out who is racing who
    sub_df[['Season', 'Team_1', 'Team_2']] = sub_df['ID'].str.split('_', expand=True).astype(int)

    # ---------------------------------------------------------
    # STEP 2: LOAD TEAM TELEMETRY
    # We load the 2026 stats (eFG%, TO_Rate) that you calculated
    # ---------------------------------------------------------
    stats_2026 = pd.read_csv(config.STATS_2026_PATH)

    # ---------------------------------------------------------
    # STEP 3: MERGE THE DATA (The Pit Stop)
    # Attach Team 1's stats, then attach Team 2's stats
    # ---------------------------------------------------------
    # Merge Team 1
    sub_df = sub_df.merge(stats_2026, left_on=['Season', 'Team_1'], right_on=['Season', 'TeamID'], how='left')
    sub_df = sub_df.rename(columns={'eFG%': 'T1_eFG%', 'TO_Rate': 'T1_TO_Rate'}) 

    # Merge Team 2
    sub_df = sub_df.merge(stats_2026, left_on=['Season', 'Team_2'], right_on=['Season', 'TeamID'], how='left')
    sub_df = sub_df.rename(columns={'eFG%': 'T2_eFG%', 'TO_Rate': 'T2_TO_Rate'})

    # ---------------------------------------------------------
    # STEP 4: CALCULATE THE DELTAS
    # The model only understands differences, not raw numbers
    # ---------------------------------------------------------
    print("Calculating performance deltas...")
    sub_df['Delta_eFG'] = sub_df['T1_eFG%'] - sub_df['T2_eFG%']
    sub_df['Delta_TO'] = sub_df['T1_TO_Rate'] - sub_df['T2_TO_Rate']
    # (Add your other deltas here based on your features.py)

    # Grab only the Delta columns to feed into the engine
    feature_cols = [col for col in sub_df.columns if col.startswith('Delta_')]
    X_test = sub_df[feature_cols]

    # ---------------------------------------------------------
    # STEP 5: THE DYNO RUN (Predicting Probabilities)
    # ---------------------------------------------------------
    print("Running matrix through the GPU...")
    sub_df['Pred'] = model.predict_proba(X_test)[:, 1]

    # ---------------------------------------------------------
    # STEP 6: FORMAT FOR KAGGLE
    # Strict rule: Only 'ID' and 'Pred' columns allowed
    # ---------------------------------------------------------
    final_submission = sub_df[['ID', 'Pred']]
    final_submission.to_csv(config.FINAL_SUBMISSION_PATH, index=False)
    
    print(f"Boom. Checkered flag. Saved to {config.FINAL_SUBMISSION_PATH}.")

if __name__ == "__main__":
    generate_predictions()