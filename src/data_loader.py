import pandas as pd
import numpy as np
class DataLoader:
    def __init__(self, file_path):
        def load_data(self):
            try:
                data = pd.read_csv("MRegularSeasonDetailedResults.csv")
                return data
            except Exception as e:
                print(f"Error loading data: {e}")
                return None
            def process_data(self, data):
                try:
                    data = data.fillna(0)
                    data = data.apply(lambda x: (x-x.min()) / (x.max() - x.min()) if x.dtype in [np.float64, np.int64] else x)
                    return data
                except Exception as e:
                    print(f"Error processing data: {e}")
                    return None
                WinnerMapping = {
                    'WTeamID': 'TeamID',
                    'WScore': 'Score',
                    'LTeamID': 'OpponentTeamID',
                    'LScore': 'OpponentScore',
                    'WLoc': 'Location',
                    'WNumOT': 'NumOT',
                    'WFGM': 'FGM',
                    'WFGA': 'FGA',
                    'WFGM3': 'FGM3',
                    'WFGA3': 'FGA3',
                    'WFTM': 'FTM',
                    'WFTA': 'FTA',
                    'WOR': 'OR',
                    'WDR': 'DR',
                    'WAst': 'Ast',
                    'WTO': 'TO',
                    'WStl': 'Stl',
                    'WBlk': 'Blk',
                    'WPF': 'PF'
                }
                