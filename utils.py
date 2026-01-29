import pickle
import os
import pandas as pd
from itertools import combinations, chain
import numpy as np
from datetime import datetime
from math import comb, floor
from functools import lru_cache


def predict_match(home_team, away_team, model_type='rf', date='now'):
    if date == 'now':
        date = datetime.now().strftime('%m/%d/%Y')
        file = sorted(os.listdir(f'{os.getcwd()}/fifa_data/raw/'))[-1]
    else:
        available_dates = [pd.to_datetime(file.split('.')[0]) for file in os.listdir(os.getcwd()+'/fifa_data/raw') if file!='fifa_data_H2H.csv']
        date_obj = datetime.strptime(date, '%m/%d/%Y').timestamp()
        close_dict = {abs(date_obj-available_date.timestamp()) : available_date for available_date in available_dates}
        file = close_dict[min(close_dict.keys())].strftime('%Y-%m-%d')+'.csv'

    teams_dict = pd.read_csv(f'teams_dict.csv')
    df = pd.read_csv(f'{os.getcwd()}/fifa_data/raw/{file}')
    home_team_df = df[df['team_id']==home_team]
    away_team_df = df[df['team_id']==away_team]
    if home_team_df.empty == False and away_team_df.empty == False:
        cols = [col.replace(' ', '_').lower()+'_home' for col in home_team_df.columns]+[col.replace(' ', '_').lower()+'_away' for col in away_team_df.columns]
        vals = [home_team_df[col].squeeze() for col in home_team_df.columns]+[away_team_df[col].squeeze() for col in away_team_df.columns]
        vals = [x.tolist()[0] if isinstance(x, pd.Series) else x for x in vals]
        match_df = pd.DataFrame([dict(zip(cols, vals))]).drop(columns=['team_id_home', 'team_id_away'], axis=1)
        # home_result_form  away_result_form    home_score_form away_score_form

        home_team_match = teams_dict[teams_dict['team_id']==home_team]['sofifa_match'].tolist()[0]
        away_team_match = teams_dict[teams_dict['team_id']==away_team]['sofifa_match'].tolist()[0]
        h2h_df = pd.read_csv(os.getcwd()+'/fifa_data/fifa_data_H2H.csv')
        home_df = h2h_df[(h2h_df['name_home']==home_team_match)|(h2h_df['name_away']==home_team_match)]
        away_df = h2h_df[(h2h_df['name_home']==away_team_match)|(h2h_df['name_away']==away_team_match)]

        home_filtered_df = home_df[pd.to_datetime(home_df['date']) < pd.to_datetime(date)]
        away_filtered_df = away_df[pd.to_datetime(away_df['date']) < pd.to_datetime(date)]

        match_df['home_result_form'] = [0] if home_filtered_df.empty == True else home_filtered_df['home_result_form'].tolist()[-1]
        match_df['away_result_form'] = [0] if away_filtered_df.empty == True else away_filtered_df['away_result_form'].tolist()[-1]
        match_df['home_score_form'] = [0] if home_filtered_df.empty == True else home_filtered_df['home_score_form'].tolist()[-1]
        match_df['away_score_form'] = [0] if away_filtered_df.empty == True else away_filtered_df['away_score_form'].tolist()[-1]

        match_df['home_home_result_form'] = [0] if home_filtered_df.empty == True else home_filtered_df['home_home_result_form'].tolist()[-1]
        match_df['away_away_result_form'] = [0] if away_filtered_df.empty == True else away_filtered_df['away_away_result_form'].tolist()[-1]
        match_df['home_home_score_form'] = [0] if home_filtered_df.empty == True else home_filtered_df['home_home_score_form'].tolist()[-1]
        match_df['away_away_score_form'] = [0] if away_filtered_df.empty == True else away_filtered_df['away_away_score_form'].tolist()[-1]
        if 'Defensive style_Drop back' in match_df.columns:
            match_df.drop(columns=['Defensive style_Drop back'], axis=1)

    else:
        return None

    teams_dict = pd.read_csv('teams_dict.csv')
    home_team = teams_dict[teams_dict['team_id']==home_team]['odds_team'].tolist()[0]
    away_team = teams_dict[teams_dict['team_id']==away_team]['odds_team'].tolist()[0]

    # match_df.drop(columns=['name_home', 'nation_home', 'name_away', 'nation_away']).to_csv('test.csv', index=False)

    model = pickle.load(open(f'{os.getcwd()}/{model_type}.sav', 'rb'))
    prediction = model.predict(match_df.drop(columns=['name_home', 'nation_home', 'name_away', 'nation_away'], axis=1))
    confidence = model.predict_proba(match_df.drop(columns=['name_home', 'nation_home', 'name_away', 'nation_away'], axis=1))

    # print(f'{home_team} vs {away_team}: {prediction[0]}, {max(confidence.tolist()[0])}, {str(confidence.tolist()[0])}')
    
    return prediction[0], max(confidence.tolist()[0]), confidence.tolist()[0]

def split_into_chunks(lst, chunk_size):
    """Split a list into chunks of a given size."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

def round_robin_payout_chunk(odds, results, total_bet_size, parlay_split):
    """Calculate the total payout for a chunk of bets."""
    parlay_size = floor(len(odds) / parlay_split)  # Assuming parlay size is a third of the number of games
    if parlay_size == 0:  # Check to avoid zero division or no parlay case
        return 0

    # Calculate the number of possible parlays
    num_parlays = comb(len(odds), parlay_size)
    if num_parlays == 0:
        return 0

    # Calculate bet size per parlay
    bet_size_per_parlay = total_bet_size / num_parlays

    total_payout = 0
    possible_parlays = combinations(zip(odds, results), parlay_size)

    for parlay in possible_parlays:
        parlay_odds = 1
        parlay_won = True
        for odd, result in parlay:
            if result:
                parlay_odds *= odd
            else:
                parlay_won = False
                break
        if parlay_won:
            total_payout += parlay_odds * bet_size_per_parlay

    return total_payout

def round_robin_payout(odds, results, total_bet_size, parlay_split):
    """Calculate the total payout for all possible parlays of a given size, splitting the total bet size evenly among them."""
    max_bets_per_chunk = 20
    combined_total_payout = 0

    # Split the bets into chunks
    chunks = list(split_into_chunks(list(zip(odds, results)), max_bets_per_chunk))
    
    # Calculate the payout for each chunk and sum them up
    for chunk in chunks:
        chunk_odds, chunk_results = zip(*chunk)
        chunk_total_bet_size = total_bet_size * len(chunk) / len(odds)
        combined_total_payout += round_robin_payout_chunk(chunk_odds, chunk_results, chunk_total_bet_size, parlay_split)

    return combined_total_payout


def week_over_week(file, model_type='rf', window=None, value=False, confidence_rf=0.6, rf_diff=-.1, rf_odds=1, initial_investment=1000, min_bets_per_week=3, per_bet=100,
    leagues=['E0', 'D1', 'I1', 'SP1', 'N1', 'B1'], parlay_split=2):
    df = pd.read_csv(file)
    df = df[df['Div'].isin(leagues)]
    df = df[(df['confidences_'+model_type]>=confidence_rf)&(df['max_diff_'+model_type]>=rf_diff)&(df[model_type+'_odds']>=rf_odds)]
    if value == True:
        df = df[df['value_match_'+model_type]==1]

    df['Date'] = df['Date'].apply(lambda x: datetime.strptime(x, '%Y-%m-%d'))
    df['Date'] = pd.to_datetime(df['Date']) - pd.to_timedelta(7, unit='d')

    df['regular_bet_amount'] = [1]*df.shape[0]
    df['per_bet_return'] = df['returns_'+model_type].apply(lambda x: x*per_bet)
    df_prod = df.groupby([pd.Grouper(key='Date', freq='W-THU')])[[model_type+'_odds']].prod()
    df_round_robin_odds = df.groupby([pd.Grouper(key='Date', freq='W-THU')])[model_type+'_odds'].apply(list)
    df_round_robin_correct = df.groupby([pd.Grouper(key='Date', freq='W-THU')])['correct_'+model_type].apply(list)
    df_round_robin = pd.concat([df_round_robin_odds, df_round_robin_correct], axis=1)
    df_round_robin.to_csv('round_robin_test.csv', index=False)
    round_robin_payouts = []
    for _, row in df_round_robin.iterrows():
        payout = round_robin_payout(row[model_type+'_odds'], row['correct_'+model_type], 100, parlay_split)-100
        round_robin_payouts.append(payout)
    df = df.groupby([pd.Grouper(key='Date', freq='W-THU')])[['returns_'+model_type, 'per_bet_return', 'regular_bet_amount', 'correct_'+model_type]].sum()
    df['odds'] = df_prod[model_type+'_odds']
    df['round_robin'] = round_robin_payouts
    df = df[df['regular_bet_amount']>=min_bets_per_week]
    df['regular_roi'] = df['returns_'+model_type]/df['regular_bet_amount']
    df['round_robin_roi'] = df['round_robin']/100

    df_returns = ((1 + df[['regular_roi', 'round_robin_roi']]).cumprod()-1)*initial_investment+initial_investment
    df['regular_cumprod'] = df_returns['regular_roi']
    df['round_robin_cumprod'] = df_returns['round_robin_roi']
    df['regular_standard_return'] = df['regular_roi'].apply(lambda x: x*initial_investment)
    df['returns_per_bet'] = df['per_bet_return'].cumsum()
    df['round_robin_cumsum'] = df['round_robin_roi'].apply(lambda x: x*per_bet).cumsum()

    df['regular_roi'] = df['regular_roi'].apply(lambda x: str(round(x*100, 2))+'%')
    df['round_robin_roi'] = df['round_robin_roi'].apply(lambda x: str(round(x*100, 2))+'%')
    df['regular_cumprod'] = df['regular_cumprod'].apply(lambda x: round(x))
    df['round_robin_cumprod'] = df['round_robin_cumprod'].apply(lambda x: round(x))
    df['regular_standard_return'] = df['regular_standard_return'].apply(lambda x: round(x))
    df = df[['regular_roi', 'round_robin_roi', 'regular_cumprod', 'round_robin_cumprod', 'round_robin_cumsum','returns_per_bet', 'regular_bet_amount', 'correct_'+model_type]]
    df = df.rename(
            columns={
                'regular_roi': 'Return (%)',
                'round_robin_roi': 'Round Robin Return (%)',
                'regular_cumprod': 'Compounded Value',
                'returns_per_bet': 'Returns per Bet',
                'round_robin_cumprod': 'Round Robin Compounded Value',
                'round_robin_cumsum': 'Round Robin Returns per Bet',
                'regular_bet_amount': 'Total Bets',
                'correct_'+model_type: 'Correct Bets'
            }
        )

    return df
