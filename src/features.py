import pandas as pd
# Calculating the four factors for both winners and losers
def calculate_four_factors(df):
    # Estimated Posessions of winners and losers
    df['Team_Posessions']= df['Team_FGA']- df['Team_OR'] + df['Team_TO'] + (0.475 * df['Team_FTA'])
    df['Opp_Posessions']= df['Opp_FGA']- df['Opp_OR'] + df['Opp_TO'] + (0.475 * df['Opp_FTA'])
    # effective field goal percentage
    df['Team_eFG%'] = (df['Team_FGM']+0.5 * df['Team_FGM3'])/df['Team_FGA']
    df['Opp_eFG%'] = (df['Opp_FGM']+0.5 * df['Opp_FGM3'])/df['Opp_FGA']
    
    # turnover percentage
    df['Team_TO_Rate']= df['Team_TO']/df['Team_Posessions']
    df['Opp_TO_Rate']= df['Opp_TO']/df['Opp_Posessions']
    
    # offensive Rebounding Percentage
    df['Team_OR_Rate']= df['Team_OR']/(df['Team_OR']+df['Opp_DR'])
    df['Opp_OR_Rate']= df['Opp_OR']/(df['Opp_OR']+df['Team_DR'])
    
    # free throw rate
    df['Team_FT_Rate']= df['Team_FTM']/df['Team_FGA']
    df['Opp_FT_Rate']= df['Opp_FTM']/df['Opp_FGA']
    
    return df
# to prevent data leakage
def calculate_cumulative_stats(df):
    df = df.sort_values(by=['Season','TeamID','Daynum'])
    grouped = df.groupby(['Season','TeamID'])
    # defining the columns
    stats_cols=['Team_eFG%', 'Team_TO_Rate', 'Team_OR_Rate', 'Team_FT_Rate',
        'Opp_eFG%', 'Opp_TO_Rate', 'Opp_OR_Rate', 'Opp_FT_Rate']
    
    # 3. Define the new column names
    avg_cols = ['Avg_' + col for col in stats_cols]
    
    # 4. The Engine: Group, calculate expanding mean, shift, and assign back
    df[avg_cols] = df.groupby(['Season', 'TeamID'])[stats_cols].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    
    return df