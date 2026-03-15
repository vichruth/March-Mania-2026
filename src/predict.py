import pandas as pd
import joblib

def generate_predictions():
    print("Loading XGBoost model...")
    model = joblib.load('models/xgb_engine.pkl')

    print("Loading 2026 Sample Submission Grid...")
    sub_df = pd.read_csv('data/raw/SampleSubmission2026.csv')
    sub_df[['Season', 'Team_1', 'Team_2']] = sub_df['ID'].str.split('_', expand=True).astype(int)

    print("Loading latest features...")
    features_df = pd.read_csv('data/processed/features.csv')
    
    # Get the final stats for each team in 2026
    stats_2026 = features_df[features_df['Season'] == 2026].drop_duplicates(subset=['TeamID'], keep='last')

    # Merge Team 1
    sub_df = pd.merge(sub_df, stats_2026, left_on=['Season', 'Team_1'], right_on=['Season', 'TeamID'], how='left')
    sub_df = sub_df.drop(columns=['TeamID', 'DayNum'], errors='ignore')
    rename_dict_t1 = {col: 'T1_' + col for col in features_df.columns if col.startswith('Avg_')}
    sub_df = sub_df.rename(columns=rename_dict_t1)

    # Merge Team 2 (FIXED: Using 'Season' instead of 'Season_x')
    sub_df = pd.merge(sub_df, stats_2026, left_on=['Season', 'Team_2'], right_on=['Season', 'TeamID'], how='left')
    sub_df = sub_df.drop(columns=['TeamID', 'DayNum'], errors='ignore')
    rename_dict_t2 = {col: 'T2_' + col for col in features_df.columns if col.startswith('Avg_')}
    sub_df = sub_df.rename(columns=rename_dict_t2)

    stats_cols = ['Avg_Team_eFG%', 'Avg_Team_TO_Rate', 'Avg_Team_OR_Rate', 'Avg_Team_FT_Rate',
                  'Avg_Opp_eFG%', 'Avg_Opp_TO_Rate', 'Avg_Opp_OR_Rate', 'Avg_Opp_FT_Rate']

    # Calculate Deltas safely
    for stat in stats_cols:
        sub_df['Delta_' + stat] = pd.to_numeric(sub_df['T1_' + stat], errors='coerce') - pd.to_numeric(sub_df['T2_' + stat], errors='coerce')

    feature_cols = ['Delta_' + stat for stat in stats_cols]
    
    # Fill missing matchups with 0 difference (50/50 prediction) and force float
    X_test = sub_df[feature_cols].fillna(0).astype(float)

    print("Predicting probabilities...")
    sub_df['Pred'] = model.predict_proba(X_test)[:, 1]

    final_submission = sub_df[['ID', 'Pred']]
    final_submission.to_csv('submission.csv', index=False)
    print("Done! submission.csv created.")

if __name__ == "__main__":
    generate_predictions()