import os
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

def train_and_save_model():
    print("Loading data...")
    csv_path = 'data/results.csv'
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please download it first.")
        
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Split played and upcoming matches
    df_played = df.dropna(subset=['home_score', 'away_score']).copy()
    print(f"Total played matches: {len(df_played)}")
    
    # Identify all teams
    all_teams = sorted(list(set(df_played['home_team']).union(set(df_played['away_team']))))
    print(f"Total unique teams: {len(all_teams)}")
    
    # Initialize ratings and histories
    elo_ratings = {team: 1500.0 for team in all_teams}
    team_history = {team: [] for team in all_teams} # list of (goals_scored, goals_conceded)
    elo_history = {team: [] for team in all_teams}   # list of (date, elo)
    
    home_elos = []
    away_elos = []
    home_scored_avg = []
    home_conceded_avg = []
    away_scored_avg = []
    away_conceded_avg = []
    
    print("Computing Elo ratings and team form chronologically...")
    for idx, row in df_played.iterrows():
        date = row['date']
        home = row['home_team']
        away = row['away_team']
        
        h_elo = elo_ratings[home]
        a_elo = elo_ratings[away]
        
        home_elos.append(h_elo)
        away_elos.append(a_elo)
        
        # Track Elo history (downsampled to last 100 matches to keep assets small)
        if len(elo_history[home]) < 100:
            elo_history[home].append((date, h_elo))
        else:
            elo_history[home].pop(0)
            elo_history[home].append((date, h_elo))
            
        if len(elo_history[away]) < 100:
            elo_history[away].append((date, a_elo))
        else:
            elo_history[away].pop(0)
            elo_history[away].append((date, a_elo))
            
        # Get recent form (last 5 matches) before this match
        h_hist = team_history[home][-5:]
        a_hist = team_history[away][-5:]
        
        if len(h_hist) > 0:
            h_scored = np.mean([x[0] for x in h_hist])
            h_conceded = np.mean([x[1] for x in h_hist])
        else:
            h_scored = 1.3
            h_conceded = 1.3
            
        if len(a_hist) > 0:
            a_scored = np.mean([x[0] for x in a_hist])
            a_conceded = np.mean([x[1] for x in a_hist])
        else:
            a_scored = 1.3
            a_conceded = 1.3
            
        home_scored_avg.append(h_scored)
        home_conceded_avg.append(h_conceded)
        away_scored_avg.append(a_scored)
        away_conceded_avg.append(a_conceded)
        
        # Update histories
        h_score = row['home_score']
        a_score = row['away_score']
        team_history[home].append((h_score, a_score))
        team_history[away].append((a_score, h_score))
        
        # Elo calculations
        tourn = row['tournament']
        if tourn == 'FIFA World Cup':
            k = 60
        elif 'qualification' in tourn.lower():
            k = 40
        elif tourn in ['UEFA Euro', 'Copa América', 'African Cup of Nations', 'AFC Asian Cup', 'Gold Cup']:
            k = 50
        elif tourn == 'Friendly':
            k = 20
        else:
            k = 30
            
        # Apply Home Advantage (+100 Elo points for home team in non-neutral venue)
        h_adj = 0 if row['neutral'] else 100
        dr = a_elo - (h_elo + h_adj)
        e_home = 1 / (1 + 10**(dr / 400))
        e_away = 1 - e_home
        
        # S values
        if h_score > a_score:
            s_home, s_away = 1.0, 0.0
        elif h_score < a_score:
            s_home, s_away = 0.0, 1.0
        else:
            s_home, s_away = 0.5, 0.5
            
        # Update Elo
        elo_ratings[home] = h_elo + k * (s_home - e_home)
        elo_ratings[away] = a_elo + k * (s_away - e_away)

    df_played['home_elo'] = home_elos
    df_played['away_elo'] = away_elos
    df_played['elo_diff'] = df_played['home_elo'] - df_played['away_elo']
    df_played['home_scored_avg'] = home_scored_avg
    df_played['home_conceded_avg'] = home_conceded_avg
    df_played['away_scored_avg'] = away_scored_avg
    df_played['away_conceded_avg'] = away_conceded_avg

    # Set target (0 = Away Win, 1 = Draw, 2 = Home Win)
    def get_target(row):
        if row['home_score'] > row['away_score']:
            return 2
        elif row['home_score'] < row['away_score']:
            return 0
        else:
            return 1
            
    df_played['target'] = df_played.apply(get_target, axis=1)
    
    # Model features
    features = ['home_elo', 'away_elo', 'elo_diff', 'neutral', 
                'home_scored_avg', 'home_conceded_avg', 
                'away_scored_avg', 'away_conceded_avg']
    
    # Prepare datasets (train post-1980 to capture modern football trends)
    train_mask = (df_played['date'] >= '1980-01-01') & (df_played['date'] < '2022-01-01')
    test_mask = df_played['date'] >= '2022-01-01'
    
    X = df_played[features].copy()
    X['neutral'] = X['neutral'].astype(int)
    y = df_played['target']
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    print(f"Training size: {len(X_train)} matches (1980-2021)")
    print(f"Testing size: {len(X_test)} matches (2022-present)")
    
    model = LogisticRegression(max_iter=10000, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)
    
    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, probs)
    
    print(f"Model Training Complete.")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Log Loss: {ll:.4f}")
    
    print("Computing feature importances...")
    from sklearn.inspection import permutation_importance
    perm_importance = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
    feature_importances = dict(zip(features, perm_importance.importances_mean))
    print(f"Feature Importances: {feature_importances}")
    
    # Save model and current rating/history states
    # For simulation, we need the final history and final Elo ratings
    # Also downsample elo_history for visualization to at most 100 elements
    downsampled_elo_history = {}
    for team, history in elo_history.items():
        # Make sure the last elo rating is included
        current_elo = elo_ratings[team]
        # Store as tuples of (str(date), elo)
        downsampled_elo_history[team] = [(str(d.date()), e) for d, e in history]
        if len(downsampled_elo_history[team]) == 0 or downsampled_elo_history[team][-1][1] != current_elo:
            # Add latest date/elo if not present
            downsampled_elo_history[team].append((str(df_played['date'].max().date()), current_elo))
            
    assets = {
        'model_coef': model.coef_,
        'model_intercept': model.intercept_,
        'latest_elos': elo_ratings,
        'latest_history': {team: team_history[team][-5:] for team in all_teams},
        'elo_history': downsampled_elo_history,
        'features': features,
        'all_teams': all_teams,
        'feature_importances': feature_importances
    }
    
    os.makedirs('data', exist_ok=True)
    assets_path = 'data/model_assets.pkl'
    with open(assets_path, 'wb') as f:
        pickle.dump(assets, f)
        
    print(f"Model assets successfully saved to {assets_path}!")

if __name__ == '__main__':
    train_and_save_model()
