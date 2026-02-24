import pandas as pd
class DataLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.winner_mapping = {
            'WTeamID': 'TeamID',
            'LTeamID': 'OppID',
            'WScore': 'Team_Score',
            'LScore': 'Opp_Score',
            'WFGM': 'Team_FGM',
            'LFGM': 'Opp_FGM',
            'WFGA': 'Team_FGA',
            'LFGA': 'Opp_FGA',
            'WFGM3': 'Team_FGM3',
            'LFGM3': 'Opp_FGM3',
            'WFTM': 'Team_FTM',
            'LFTM': 'Opp_FTM',
            'WFTA': 'Team_FTA',
            'LFTA': 'Opp_FTA',
            'WOR': 'Team_OR',
            'LOR': 'Opp_OR',
            'WDR': 'Team_DR',
            'LDR': 'Opp_DR',
            'WAst': 'Team_Ast',
            'LAst': 'Opp_Ast',
            'WTO': 'Team_TO',
            'LTO': 'Opp_TO',
            'WStl': 'Team_Stl',
            'LStl': 'Opp_Stl',
            'WBlk': 'Team_Blk',
            'LBlk': 'Opp_Blk',
            'WPF': 'Team_PF',
            'LPF': 'Opp_PF',
            'NumOT': 'NumOT' 
        }
        self.loser_mapping = {
            'WTeamID': 'OppID',
            'LTeamID': 'TeamID',
            'WScore': 'Opp_Score',
            'LScore': 'Team_Score',
            'WFGM': 'Opp_FGM',
            'LFGM': 'Team_FGM',
            'WFGA': 'Opp_FGA',
            'LFGA': 'Team_FGA',
            'WFGM3': 'Opp_FGM3',
            'LFGM3': 'Team_FGM3',
            'WFTM': 'Opp_FTM',
            'LFTM': 'Team_FTM',
            'WFTA': 'Opp_FTA',
            'LFTA': 'Team_FTA',
            'WOR': 'Opp_OR',
            'LOR': 'Team_OR',
            'WDR': 'Opp_DR',
            'LDR': 'Team_DR',
            'WAst': 'Opp_Ast',
            'LAst': 'Team_Ast',
            'WTO': 'Opp_TO',
            'LTO': 'Team_TO',
            'WStl': 'Opp_Stl',
            'LStl': 'Team_Stl',
            'WBlk': 'Opp_Blk',
            'LBlk': 'Team_Blk',
            'WPF': 'Opp_PF',
            'LPF': 'Team_PF',
        }
    def build_symmetric_dataset(self):
        data = pd.read_csv(self.file_path)
        winner_data = data.rename(columns=self.winner_mapping)
        winner_data['Result']=1
        loser_data = data.rename(columns=self.loser_mapping)
        loser_data['Result']=0
        combined_data = pd.concat([winner_data, loser_data],ignore_index=True)
        combined_data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)
        return combined_data
    