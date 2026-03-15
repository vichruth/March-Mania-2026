import pandas as pd
import numpy as np
import os

def build_training_matrix(tourney_file_path, features_file_path):
    df = pd.read_csv(tourney_file_path)
    features_df = pd.read_csv(features_file_path)

    season_stats = features_df.sort_values('DayNum').drop_duplicates(subset=['Season', 'TeamID'], keep='last')
    
    keep_cols = ['Season', 'TeamID'] + [c for c in season_stats.columns if c.startswith('Avg_')]
    season_stats = season_stats[keep_cols]

    mask = np.random.rand(len(df)) < 0.5
    df['Team_1'] = np.where(mask, df['WTeamID'], df['LTeamID'])
    df['Team_2'] = np.where(mask, df['LTeamID'], df['WTeamID'])
    df['Target'] = np.where(mask, 1, 0)

    columns_to_drop = ['WTeamID', 'LTeamID', 'WScore', 'LScore', 'WLoc', 'NumOT']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    df = pd.merge(df, season_stats, left_on=['Season', 'Team_1'], right_on=['Season', 'TeamID'], how='inner')
    df = df.drop(columns=['TeamID'])
    rename_dict_t1 = {col: 'T1_' + col for col in season_stats.columns if col.startswith('Avg_')}
    df = df.rename(columns=rename_dict_t1)

    df = pd.merge(df, season_stats, left_on=['Season', 'Team_2'], right_on=['Season', 'TeamID'], how='inner')
    df = df.drop(columns=['TeamID'])
    rename_dict_t2 = {col: 'T2_' + col for col in season_stats.columns if col.startswith('Avg_')}
    df = df.rename(columns=rename_dict_t2)

    stats_cols = ['Avg_Team_eFG%', 'Avg_Team_TO_Rate', 'Avg_Team_OR_Rate', 'Avg_Team_FT_Rate',
                  'Avg_Opp_eFG%', 'Avg_Opp_TO_Rate', 'Avg_Opp_OR_Rate', 'Avg_Opp_FT_Rate']

    for stat in stats_cols:
        df['Delta_' + stat] = pd.to_numeric(df['T1_' + stat], errors='coerce') - pd.to_numeric(df['T2_' + stat], errors='coerce')
        df = df.drop(columns=['T1_' + stat, 'T2_' + stat])

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    return df.dropna()

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    print("Building the training matrix...")
    final_matrix = build_training_matrix("data/raw/MNCAATourneyCompactResults.csv", "data/processed/features.csv")
    final_matrix.to_csv("data/processed/training_matrix.csv", index=False)
    print(f"Matrix successfully saved! Total rows generated: {len(final_matrix)}")