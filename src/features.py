import pandas as pd
import numpy as np
class calculate_four_factors:
    def __init__(self, data_loader):
        self.data_loader = data_loader
    # Estimated Posessions of winners and losers
    df['Team_Posessions']= df['Team_FGA']- df['Team_OR'] + df['Team_TO'] + (0.475 * df['Team_FTA'])
    df['Opp_Posessions']= df['Opp_FGA']- df['Opp_OR'] + df['Opp_TO'] + (0.475 * df['Opp_FTA'])
    
    # Calculating the four factors for both winners and losers
    def calculate_four_factors(self, df):
        # effective field goal percentage
        df['Team_eFG%'] = (df['Team_FGM']+0.5 * df['Team_FGM3'])/df['Team_FGA']
        df['Opp_eFG%'] = (df['Opp_FGM']+0.5 * df['Opp_FGM3'])/df['Opp_FGA']
        
        # turnover percentage
        df['Team_TO_Rate']= df['Team_TO']/df['Team_Posessions']
        df['Opp_TO_Rate']= df['Opp_TO']/df['Opp_Posessions']
        
        # offensive Rebounding Percentage
        df['Team_OR_Rate']= df['Team_OR']/(df['Team_OR']+df['Opp_OR'])
        df['Opp_OR_Rate']= df['Opp_OR']/(df['Opp_OR']+df['Team_OR'])
        
        # free throw rate
        df['Team_FT_Rate']= df['Team_FTM']/df['Team_FGA']
        df['Opp_FT_Rate']= df['Opp_FTM']/df['Opp_FGA']
        
        