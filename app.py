import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from utils import predict_match, week_over_week

# Disclaimer modal
if 'disclaimer_accepted' not in st.session_state:
    st.session_state['disclaimer_accepted'] = False

if not st.session_state['disclaimer_accepted']:
    st.title('Disclaimer')
    st.markdown("""
    **IMPORTANT DISCLAIMER:**
    
    The returns shown in this application are NOT guaranteed to continue for any period of time. They are simply an indication of what future returns may look like.
    
    By using this application, you agree that the creators and owners are not legally responsible for any losses incurred due to gambling. Gambling involves significant risk and returns are NEVER guaranteed.
    
    Never gamble more than you can afford to lose and please gamble responsibly. Do not gamble if you are under the legal required age in your jurisdiction.
    
    If you are struggling with a gambling addiction, help is available:
    - 1-800-GAMBLER (US)
    - [BeGambleAware.org (UK)](https://www.begambleaware.org/)
    """)
    
    if st.button('I Agree', type='primary'):
        st.session_state['disclaimer_accepted'] = True
        st.rerun()
else:
    ### intro
    st.title('Match Mystic')
    st.image('matchmystic.jpg', width=350)
    st.markdown("""
    The following is an football analytics tool.\n
    You can use the following models for your analysis:\n
     - Lastest model: A random forest model trained on all data including the current and last seasons (not available in "Test and Predict" section)\n
     - Likelihood Ranger: A [logistic regression](https://en.wikipedia.org/wiki/Logistic_regression) model trained on seasons 21-23\n
     - Result Finder: A [random forest](https://en.wikipedia.org/wiki/Random_forest) model trained on seasons 21-23\n
     - Machine Learning Predictor: A [neural network (multi-layered perceptron)](https://en.wikipedia.org/wiki/Feedforward_neural_network) model trained on seasons 21-23
    """)
tab_upcoming, tab_custom, tab_test_predict = st.tabs(['Upcoming Matches', 'Pick Matchups', 'Test and Predict'])

### util dfs
teams_df = pd.read_csv('teams_dict.csv')

model_dict = {'Lastest model': 'latest', 'Likelihood Ranger': 'lr', 'Result Finder': 'rf', 'Machine Learning Predictor': 'mlp'}

### scheduled matchups
with tab_upcoming:
	model_select_upcoming = st.selectbox('Select a model you would like to work with for upcoming matches', ('Lastest model', 'Likelihood Ranger', 'Result Finder', 'Machine Learning Predictor'))
	chosen_model = model_dict[model_select_upcoming]
	upcoming_matches_df = pd.read_csv('match_schedule_predicted.csv').dropna()
	upcoming_matches_df = upcoming_matches_df[['Date', 'Home', 'Away', 'home_team_id', 'away_team_id', 'league',
				'home_odd', 'draw_odd', 'away_odd',
				'confidence_'+chosen_model, chosen_model+'_1', chosen_model+'_X', chosen_model+'_2', 
				'value_1_'+chosen_model, 'value_X_'+chosen_model, 'value_2_'+chosen_model, 'max_diff_'+chosen_model, 'value_call_'+chosen_model]]

	schedule_header = st.header('Upcoming matches')

	leagues_dict = {'English Premier League': 'E0', 'Spanish La Liga': 'SP1', 'German Bundesliga': 'D1', 'Italian Serie A': 'I1', 'French Ligue 1': 'F1', 'Dutch Eredivisie': 'N1', 'Belgian Pro League': 'B1', 'Portuguese Primeira Liga': 'P1', 'Scottish Premiership': 'SC0', 'Turkish Süper Lig': 'T1'}

	league_select = st.selectbox('Select a league', list(leagues_dict.keys()))

	upcoming_matches_df = upcoming_matches_df[upcoming_matches_df['league']==leagues_dict[league_select]]
	if upcoming_matches_df.empty:
		st.warning('There are no upcoming matches for the league you selected!')

	else:
		upcoming_matches_df['matchup'] = upcoming_matches_df['Home']+' vs '+upcoming_matches_df['Away']+' ('+upcoming_matches_df['Date']+')'
		upcoming_options = st.selectbox('Choose an upcoming matchup', tuple(upcoming_matches_df['matchup'].tolist()))

		selected_upcoming_df = upcoming_matches_df[upcoming_matches_df['matchup'] == upcoming_options].rename(columns={chosen_model+'_1': 'Home win', chosen_model+'_X': 'Draw', chosen_model+'_2': 'Away win'})
		probability_fig = go.Figure()

		selected_upcoming_df['vig'] = 1/selected_upcoming_df['home_odd']+1/selected_upcoming_df['draw_odd']+1/selected_upcoming_df['away_odd']
		selected_upcoming_df['home_vigless'] = 1/(selected_upcoming_df['vig']/(1/selected_upcoming_df['home_odd']))
		selected_upcoming_df['draw_vigless'] = 1/(selected_upcoming_df['vig']/(1/selected_upcoming_df['draw_odd']))
		selected_upcoming_df['away_vigless'] = 1/(selected_upcoming_df['vig']/(1/selected_upcoming_df['away_odd']))

		probability_fig.add_trace(
			go.Bar(
				x=['Home win (AI)', 'Home win (Odds)'],
				y=[selected_upcoming_df['Home win'].tolist()[0]*100, selected_upcoming_df['home_vigless'].tolist()[0]*100],
				name='Home Probabilities',
				marker_color=['#48F91D', '#69C46C']
				)
			)
		probability_fig.add_trace(
			go.Bar(
				x=['Draw (AI)', 'Draw (Odds)'],
				y=[selected_upcoming_df['Draw'].tolist()[0]*100, selected_upcoming_df['draw_vigless'].tolist()[0]*100],
				name='Draw Probabilities',
				marker_color=['#FBD70E', '#EDDB74']
				)
			)
		probability_fig.add_trace(
			go.Bar(
				x=['Away win (AI)', 'Away win (Odds)'],
				y=[selected_upcoming_df['Away win'].tolist()[0]*100, selected_upcoming_df['away_vigless'].tolist()[0]*100],
				name='Away Probabilities',
				marker_color=['#F52C0C', '#FA8E7D']
				)
			)
		probability_fig.update_layout(
			title='Predicted Match Outcomes - AI vs Odds (Bet365)',
			xaxis_title='Result',
			yaxis_title='Probability (%)',
			barmode='group'
		)
		st.plotly_chart(probability_fig)

		odds_fig = go.Figure()
		odds_fig.add_trace(
			go.Bar(
				x=['Predicted Home Odds', 'Actual Home Odds'],
				y=[1/selected_upcoming_df['Home win'].tolist()[0], selected_upcoming_df['home_odd'].tolist()[0]],
				name='Home Odds',
				marker_color=['#48F91D', '#69C46C']
				)
			)
		odds_fig.add_trace(
			go.Bar(
				x=['Predicted Draw Odds', 'Actual Draw Odds'],
				y=[1/selected_upcoming_df['Draw'].tolist()[0], selected_upcoming_df['draw_odd'].tolist()[0]],
				name='Draw Odds',
				marker_color=['#FBD70E', '#EDDB74']
				)
			)
		odds_fig.add_trace(
			go.Bar(
				x=['Predicted Away Odds', 'Actual Away Odds'],
				y=[1/selected_upcoming_df['Away win'].tolist()[0], selected_upcoming_df['away_odd'].tolist()[0]],
				name='Away Odds',
				marker_color=['#F52C0C', '#FA8E7D']
				)
			)
		odds_fig.update_layout(
			title='Predicted vs Actual Odds (Bet365)',
			xaxis_title='Result',
			yaxis_title='Odds',
			barmode='group'
		)
		st.plotly_chart(odds_fig)

		value_fig = go.Figure()
		value_fig.add_trace(
			go.Bar(
				x=['Home Odds Value', 'Draw Odds Value', 'Away Odds Value'],
				y=[selected_upcoming_df['value_1_'+chosen_model].tolist()[0]*100, selected_upcoming_df['value_X_'+chosen_model].tolist()[0]*100, selected_upcoming_df['value_2_'+chosen_model].tolist()[0]*100],
				name='Home Odds',
				marker_color=['#48F91D', '#FBD70E', '#F52C0C']
				)
			)
		value_fig.update_layout(
			title='Predicted Value over Odds (Bet365)',
			xaxis_title='Result',
			yaxis_title='Value (%)',
			barmode='group'
		)
		st.plotly_chart(value_fig)


### pick own matchup
with tab_custom:
	model_select_custom = st.selectbox('Select a model you would like to work with for custom matchups', ('Lastest model', 'Likelihood Ranger', 'Result Finder', 'Machine Learning Predictor'))

	choose_teams_header = st.header('Try picking your own matchup')

	leagues_options = st.selectbox('Choose league', 
		('English Premier League', 'Spanish La Liga', 'German Bundesliga', 'Italian Serie A', 'French Ligue 1', 'Dutch Eredivisie', 'Belgian Pro League', 'Portuguese Primeira Liga', 'Scottish Premiership', 'Turkish Süper Lig')
		)

	option_mapping = {
		'English Premier League': tuple(sorted(teams_df[teams_df['league']=='Premier League']['schedule_match'])),
		'Spanish La Liga': tuple(sorted(teams_df[teams_df['league']=='La Liga']['schedule_match'])),
		'German Bundesliga': tuple(sorted(teams_df[teams_df['league']=='Bundesliga']['schedule_match'])),
		'Italian Serie A': tuple(sorted(teams_df[teams_df['league']=='Serie A']['schedule_match'])),
		'French Ligue 1': tuple(sorted(teams_df[teams_df['league']=='Ligue 1']['schedule_match'])),
		'Dutch Eredivisie': tuple(sorted(teams_df[teams_df['league']=='Eredivisie']['schedule_match'])),
		'Belgian Pro League': tuple(sorted(teams_df[teams_df['league']=='Jupiler Pro League']['schedule_match'])),
		'Portuguese Primeira Liga': tuple(sorted(teams_df[teams_df['league']=='Primeira Liga']['schedule_match'])),
		'Scottish Premiership': tuple(sorted(teams_df[teams_df['league']=='Premiership']['schedule_match'])),
		'Turkish Süper Lig': tuple(sorted(teams_df[teams_df['league']=='Süper Lig']['schedule_match']))
	}

	home_team_options = st.selectbox('Choose home team', option_mapping[leagues_options], index=0)
	away_team_options = st.selectbox('Choose away team', option_mapping[leagues_options], index=1)

	home_id = teams_df[teams_df['schedule_match']==home_team_options]['team_id'].tolist()[0]
	away_id = teams_df[teams_df['schedule_match']==away_team_options]['team_id'].tolist()[0]

	prediction, confidence, all_results = predict_match(home_id, away_id, model_type=model_dict[model_select_custom])

	if home_team_options == away_team_options:
		st.warning("""Make sure to select different teams! A team can't play against itself 😃""")

	else:
		result = ''
		if prediction == 3:
			result = f'{home_team_options} win'
		elif prediction == 1:
			result = 'Draw'
		else:
			result = f'{away_team_options} win'

		home_win_chance = all_results[2]
		draw_chance = all_results[1]
		away_win_chance = all_results[0]

		custom_pick_fig = go.Figure()
		custom_pick_fig.add_trace(
			go.Pie(
				labels=[f'{home_team_options} win', f'Draw', f'{away_team_options} win'], 
				values=[home_win_chance, draw_chance, away_win_chance],
				hole=.7,
				marker=dict(
					colors=[
						'#48F91D', 
						'#FBD70E', 
						'#F52C0C'
						]
					)
				)
			)
		custom_pick_fig.update_traces()
		st.plotly_chart(custom_pick_fig)

### historical models
with tab_test_predict:
	st.header('Experiment with historical models')

	st.markdown("""
	All of the following historical models are trained on the same data from 8/2021 to 6/2023, but they are randomized, hence giving separate results. The following results are from the most recent season, 2023-24. You can test the parameters to see the returns. Depending on the results, you can then determine which model you prefer to use for upcoming matches.
	""")

	historical_model_select = st.selectbox('Choose a model', ('Likelihood Ranger', 'Result Finder', 'Machine Learning Predictor'))

	historical_model_dict = {'Likelihood Ranger': 'lr', 'Result Finder': 'rf', 'Machine Learning Predictor': 'mlp'}

	value_bets = st.radio('Only select value bets', ('Yes', 'No'))
	minimum_confidence = st.text_input('Minimum confidence level (%)', value='50')
	minimum_value = st.text_input('Minimum predicted value (%)', value='1') if value_bets == 'Yes' else '-100'
	minimum_odds = st.text_input('Minimum betting odds (Decimal)', value='1.0')
	min_bets_per_week = st.text_input('Minimum bets per week', value='3')
	initial_investment = st.text_input('Starting value (for cumponded returns)', value='1000')
	per_bet = st.text_input('Amount per bet (for returns per bet)', value='100')
	leagues_selected = st.multiselect('Select leagues', 
		('English Premier League', 'Spanish La Liga', 'German Bundesliga', 'Italian Serie A', 'French Ligue 1', 'Dutch Eredivisie', 'Belgian Pro League', 'Portuguese Primeira Liga', 'Scottish Premiership', 'Turkish Süper Lig'),
		default=('English Premier League', 'Spanish La Liga', 'German Bundesliga', 'Italian Serie A', 'French Ligue 1', 'Dutch Eredivisie', 'Belgian Pro League', 'Portuguese Primeira Liga', 'Scottish Premiership', 'Turkish Süper Lig'))
	leagues_dict = {'English Premier League': 'E0', 'Spanish La Liga': 'SP1', 'German Bundesliga': 'D1', 'Italian Serie A': 'I1', 'French Ligue 1': 'F1', 'Dutch Eredivisie': 'N1', 'Belgian Pro League': 'B1', 'Portuguese Primeira Liga': 'P1', 'Scottish Premiership': 'SC0', 'Turkish Süper Lig': 'T1'}
	parlay_split = st.text_input('Choose the parlay split', value='2')

	historical_results_df = week_over_week(
		'all_23_24.csv',
		model_type=historical_model_dict[historical_model_select],
		window=None,
		value=True if value_bets == 'Yes' else False,
		confidence_rf=float(minimum_confidence)/100,
		rf_diff=float(minimum_value)/100,
		rf_odds=float(minimum_odds),
		initial_investment=float(initial_investment),
		min_bets_per_week=float(min_bets_per_week),
		per_bet=float(per_bet),
		leagues=[leagues_dict[x] for x in leagues_selected],
		parlay_split=float(parlay_split))

	returns_fig = make_subplots(specs=[[{"secondary_y": True}]])
	returns_fig.add_trace(
		go.Scatter(
			x=historical_results_df.index, 
			y=historical_results_df['Compounded Value'],
			name='Compounded Value',
			),
		secondary_y=False
		)
	returns_fig.add_trace(
		go.Scatter(
			x=historical_results_df.index, 
			y=historical_results_df['Returns per Bet'],
			name='Returns per Bet',
			),
		secondary_y=False
		)
	returns_fig.add_trace(
		go.Bar(
			x=historical_results_df.index, 
			y=historical_results_df['Return (%)'],
			name='Return (%)',
			opacity=0.5
			),
		secondary_y=True
		)
	returns_fig.update_layout(
		title='Predicted returns in 2023-24 season',
		# xaxis_title='Week',
		# yaxis_title='Value',
	)
	st.plotly_chart(returns_fig)

	round_robin_fig = make_subplots(specs=[[{"secondary_y": True}]])
	round_robin_fig.add_trace(
		go.Scatter(
			x=historical_results_df.index, 
			y=historical_results_df['Round Robin Compounded Value'],
			name='Compounded Value',
			line=dict(color='red')
			),
		secondary_y=False
		)
	round_robin_fig.add_trace(
		go.Scatter(
			x=historical_results_df.index, 
			y=historical_results_df['Round Robin Returns per Bet'],
			name='Returns per Bet',
			line=dict(color='palevioletred')
			),
		secondary_y=False
		)
	round_robin_fig.add_trace(
		go.Bar(
			x=historical_results_df.index, 
			y=historical_results_df['Round Robin Return (%)'],
			name='Return (%)',
			opacity=0.5,
			marker=dict(color='red')
			),
		secondary_y=True
		)
	round_robin_fig.update_layout(
		title='Predicted round robin returns in 2023-24 season',
		# xaxis_title='Week',
		# yaxis_title='Value',
	)
	st.plotly_chart(round_robin_fig)

	st.markdown('''
Using the parameters and model you selected above, get picks for the upcoming week.
		''')

	upcoming_df = pd.read_csv('match_schedule_predicted.csv')
	chosen_model = historical_model_dict[historical_model_select]
	if st.button('Get upcoming picks', type='primary'):
		if value_bets == 'Yes':
			upcoming_df = upcoming_df[upcoming_df['value_call_'+chosen_model]==upcoming_df['prediction_'+chosen_model]]
		mapping = {3: 'home_odd', 1: 'draw_odd', 0: 'away_odd'}
		upcoming_df['Odds'] = upcoming_df.apply(lambda row: row[mapping[row['prediction_'+chosen_model]]] if row['prediction_'+chosen_model] in mapping else np.nan, axis=1)
		upcoming_df = upcoming_df[
			(upcoming_df['confidence_'+chosen_model]>=float(minimum_confidence)/100)&
			(upcoming_df['max_diff_'+chosen_model]>=float(minimum_value)/100)&
			(upcoming_df['Odds']>=float(minimum_odds))&
			(upcoming_df['league'].isin([leagues_dict[x] for x in leagues_selected]))
			]
		result_dict = {3: 'Home win', 1: 'Draw', 0: 'Away win'}
		upcoming_df = upcoming_df[['Date', 'Home', 'Away', 'prediction_'+chosen_model, 'confidence_'+chosen_model, 'max_diff_'+chosen_model, 'Odds']]
		upcoming_df['prediction_'+chosen_model] = upcoming_df['prediction_'+chosen_model].apply(lambda x: result_dict[x])
		upcoming_df['confidence_'+chosen_model] = upcoming_df['confidence_'+chosen_model].apply(lambda x: str(round(x*100, 2))+'%')
		upcoming_df['max_diff_'+chosen_model] = upcoming_df['max_diff_'+chosen_model].apply(lambda x: str(round(x*100, 2))+'%')
		upcoming_df['Odds'] = upcoming_df['Odds'].apply(lambda x: str(round(x, 2)))
		upcoming_df = upcoming_df.rename(columns={'prediction_'+chosen_model: 'Prediction', 'confidence_'+chosen_model: 'Confidence', 'max_diff_'+chosen_model: 'Value'})
		if value_bets == 'No':
			upcoming_df = upcoming_df.drop(columns=['Value'])
		st.table(upcoming_df.reset_index(drop=True))

