import pandas as pd
import os

def calculate_four_factors(df):
    df['Team_Posessions'] = df['Team_FGA'] - df['Team_OR'] + df['Team_TO'] + (0.475 * df['Team_FTA'])
    df['Opp_Posessions'] = df['Opp_FGA'] - df['Opp_OR'] + df['Opp_TO'] + (0.475 * df['Opp_FTA'])
    
    df['Team_eFG%'] = (df['Team_FGM'] + 0.5 * df['Team_FGM3']) / df['Team_FGA']
    df['Opp_eFG%'] = (df['Opp_FGM'] + 0.5 * df['Opp_FGM3']) / df['Opp_FGA']
    
    df['Team_TO_Rate'] = df['Team_TO'] / df['Team_Posessions']
    df['Opp_TO_Rate'] = df['Opp_TO'] / df['Opp_Posessions']
    
    df['Team_OR_Rate'] = df['Team_OR'] / (df['Team_OR'] + df['Opp_DR'])
    df['Opp_OR_Rate'] = df['Opp_OR'] / (df['Opp_OR'] + df['Team_DR'])
    
    df['Team_FT_Rate'] = df['Team_FTM'] / df['Team_FGA']
    df['Opp_FT_Rate'] = df['Opp_FTM'] / df['Opp_FGA']
    return df

def calculate_cumulative_stats(df):
    df = df.sort_values(by=['Season', 'TeamID', 'DayNum'])
    stats_cols = ['Team_eFG%', 'Team_TO_Rate', 'Team_OR_Rate', 'Team_FT_Rate',
                  'Opp_eFG%', 'Opp_TO_Rate', 'Opp_OR_Rate', 'Opp_FT_Rate']
    
    avg_cols = ['Avg_' + col for col in stats_cols]
    
    df[avg_cols] = df.groupby(['Season', 'TeamID'])[stats_cols].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    return df

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    
    print("Loading raw data...")
    # Load both Men's and Women's regular season data to handle both tournaments
    mens = pd.read_csv("data/raw/MRegularSeasonDetailedResults.csv")
    womens = pd.read_csv("data/raw/WRegularSeasonDetailedResults.csv")
    df = pd.concat([mens, womens], ignore_index=True)
    
    # Standardize column names for the function
    df = df.rename(columns={'WTeamID': 'TeamID', 'WFGM': 'Team_FGM', 'WFGA': 'Team_FGA', 
                            'WFGM3': 'Team_FGM3', 'WFTM': 'Team_FTM', 'WFTA': 'Team_FTA', 
                            'WOR': 'Team_OR', 'WDR': 'Team_DR', 'WTO': 'Team_TO',
                            'LFGM': 'Opp_FGM', 'LFGA': 'Opp_FGA', 'LFGM3': 'Opp_FGM3', 
                            'LFTM': 'Opp_FTM', 'LFTA': 'Opp_FTA', 'LOR': 'Opp_OR', 
                            'LDR': 'Opp_DR', 'LTO': 'Opp_TO'})
    
    print("Calculating Four Factors...")
    df = calculate_four_factors(df)
    
    print("Calculating Cumulative Stats (Shifting to prevent leakage)...")
    df = calculate_cumulative_stats(df)
    
    df = df.dropna(subset=['Avg_Team_eFG%']) # Drop rows without historical data
    df.to_csv("data/processed/features.csv", index=False)
    print("Saved to data/processed/features.csv")