import pandas as pd
import numpy as np

def build_training_matrix(tourney_file_path, features_file_path):
    """
    Builds the final symmetric training matrix for XGBoost by randomizing targets
    and calculating statistical differentials between opponents.
    """
    # 1. Load the raw tournament matchups and historical features
    df = pd.read_csv(tourney_file_path)
    features_df = pd.read_csv(features_file_path)

    # 2. The Coin Flip: 50/50 Mask for Target Randomization
    mask = np.random.rand(len(df)) < 0.5

    # 3. Assign generic Team_1 and Team_2 to prevent spatial bias
    df['Team_1'] = np.where(mask, df['WTeamID'], df['LTeamID'])
    df['Team_2'] = np.where(mask, df['LTeamID'], df['WTeamID'])
    df['Target'] = np.where(mask, 1, 0)

    # 4. Burn the evidence (drop Kaggle's leaking columns)
    columns_to_drop = ['WTeamID', 'LTeamID', 'WScore', 'LScore', 'WLoc', 'NumOT']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    # 5. Merge Team 1's Historical Stats
    df = pd.merge(
        df,
        features_df,
        left_on=['Season', 'Team_1', 'DayNum'],
        right_on=['Season', 'TeamID', 'DayNum'],
        how='left'
    )
    df = df.drop(columns=['TeamID']) # Drop redundant right key
    
    # Dynamically rename incoming stats to T1_
    rename_dict_t1 = {col: 'T1_' + col for col in features_df.columns if col.startswith('Avg_')}
    df = df.rename(columns=rename_dict_t1)

    # 6. Merge Team 2's Historical Stats
    df = pd.merge(
        df,
        features_df,
        left_on=['Season', 'Team_2', 'DayNum'],
        right_on=['Season', 'TeamID', 'DayNum'],
        how='left'
    )
    df = df.drop(columns=['TeamID']) # Drop redundant right key

    # Dynamically rename incoming stats to T2_
    rename_dict_t2 = {col: 'T2_' + col for col in features_df.columns if col.startswith('Avg_')}
    df = df.rename(columns=rename_dict_t2)

    # 7. Calculate the Differentials (The actual features the model will learn)
    stats_cols = [
        'Avg_Team_eFG%', 'Avg_Team_TO_Rate', 'Avg_Team_OR_Rate', 'Avg_Team_FT_Rate',
        'Avg_Opp_eFG%', 'Avg_Opp_TO_Rate', 'Avg_Opp_OR_Rate', 'Avg_Opp_FT_Rate'
    ]

    for stat in stats_cols:
        delta_col = 'Delta_' + stat
        t1_col = 'T1_' + stat
        t2_col = 'T2_' + stat
        
        # Calculate Team 1's advantage (or disadvantage)
        df[delta_col] = df[t1_col] - df[t2_col]
        
        # Drop absolute stats to feed the model pure deltas
        df = df.drop(columns=[t1_col, t2_col])

    # Drop any rows with missing data (e.g., early season games with no history)
    df = df.dropna()

    return df

if __name__ == "__main__":
    print("Building the training matrix...")
    final_matrix = build_training_matrix("data/raw/MNCAATourneyCompactResults.csv", "data/processed/features.csv")
    final_matrix.to_csv("data/processed/training_matrix.csv", index=False)    
    print("Matrix successfully saved to data/processed/training_matrix.csv!")