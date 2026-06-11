import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os
import random

# Page config
st.set_page_config(
    page_title="World Cup Predictor & Simulator",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Navy/Gold/Glassmorphism theme)
st.markdown("""
<style>
    /* Theme color variables */
    :root {
        --primary-gold: #ffd700;
        --dark-bg: #0b111e;
        --card-bg: rgba(255, 255, 255, 0.05);
        --card-border: rgba(255, 255, 255, 0.1);
        --text-white: #ffffff;
    }
    
    /* Global background */
    .stApp {
        background-color: #0b111e;
        color: #ffffff;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #ffd700 !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(255, 215, 0, 0.2);
    }
    
    /* Tab headers */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(0, 0, 0, 0.2);
        padding: 5px;
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 5px;
        color: #b0c4de !important;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.05);
        color: #ffd700 !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(255, 215, 0, 0.1) !important;
        color: #ffd700 !important;
        border-bottom: 2px solid #ffd700 !important;
    }

    /* Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(12px);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 215, 0, 0.4);
    }
    .vs-text {
        font-size: 28px;
        font-weight: bold;
        color: #ffd700;
        text-shadow: 0 0 12px rgba(255, 215, 0, 0.4);
        margin: auto;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #ffd700, #c5a000) !important;
        color: #0b111e !important;
        font-weight: bold !important;
        font-size: 16px !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 28px !important;
        box-shadow: 0 4px 15px rgba(255, 215, 0, 0.25) !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    
    .stButton>button:hover {
        box-shadow: 0 6px 20px rgba(255, 215, 0, 0.45) !important;
        transform: scale(1.01) !important;
    }

    .stButton>button:active {
        transform: scale(0.99) !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #070c16 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Prediction progress bar container */
    .prob-container {
        display: flex;
        width: 100%;
        height: 24px;
        border-radius: 12px;
        overflow: hidden;
        margin: 15px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    .prob-bar-home {
        background-color: #2e8b57; /* SeaGreen */
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 12px;
    }
    .prob-bar-draw {
        background-color: #556b2f; /* OliveDrab */
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 12px;
    }
    .prob-bar-away {
        background-color: #b22222; /* Firebrick */
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
        font-size: 12px;
    }
    
    /* Group stand table */
    .group-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 10px;
        margin-bottom: 20px;
    }
    .group-table th {
        background-color: rgba(255, 215, 0, 0.1);
        color: #ffd700;
        text-align: left;
        padding: 6px;
        font-size: 12px;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    .group-table td {
        padding: 6px;
        font-size: 12px;
        border-bottom: 1px solid rgba(255,255,255,0.05);
    }
    .group-table tr:hover {
        background-color: rgba(255,255,255,0.02);
    }
    
    /* Bracket styling */
    .bracket-match {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 8px;
        margin-bottom: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    .bracket-team-row {
        display: flex;
        justify-content: space-between;
        padding: 2px 0;
        font-size: 12px;
    }
    .bracket-winner {
        color: #ffd700;
        font-weight: bold;
    }
    .bracket-score {
        font-weight: bold;
        color: #ffd700;
    }
</style>
""", unsafe_allow_html=True)

# Flags mapping
FLAGS = {
    'Argentina': '🇦🇷', 'Brazil': '🇧🇷', 'France': '🇫🇷', 'Germany': '🇩🇪',
    'England': '🏴󠁧󠁢󠁥󠁮󠁧󠁿', 'Spain': '🇪🇸', 'Italy': '🇮🇹', 'Portugal': '🇵🇹',
    'Netherlands': '🇳🇱', 'Belgium': '🇧🇪', 'Croatia': '🇭🇷', 'Uruguay': '🇺🇾',
    'Morocco': '🇲🇦', 'Japan': '🇯🇵', 'Senegal': '🇸🇳', 'United States': '🇺🇸',
    'Mexico': '🇲🇽', 'Canada': '🇨🇦', 'South Korea': '🇰🇷', 'Australia': '🇦🇺',
    'Switzerland': '🇨🇭', 'Denmark': '🇩🇰', 'Colombia': '🇨🇴', 'Peru': '🇵🇪',
    'Chile': '🇨🇱', 'Ecuador': '🇪🇨', 'Sweden': '🇸🇪', 'Norway': '🇳🇴',
    'Poland': '🇵🇱', 'Ukraine': '🇺🇦', 'Turkey': '🇹🇷', 'Egypt': '🇪🇬',
    'Nigeria': '🇳🇬', 'Cameroon': '🇨🇲', 'Ghana': '🇬🇭', 'Algeria': '🇩🇿',
    'Tunisia': '🇹🇳', 'Iran': '🇮🇷', 'Saudi Arabia': '🇸🇦', 'Qatar': '🇶🇦',
    'Costa Rica': '🇨🇷', 'Panama': '🇵🇦', 'Jamaica': '🇯🇲', 'Honduras': '🇭🇳',
    'New Zealand': '🇳🇿', 'Wales': '🏴󠁧󠁢󠁷󠁬󠁳󠁿', 'Scotland': '🏴󠁧󠁢󠁳󠁣󠁴󠁿', 'Northern Ireland': '🇮🇪',
    'Republic of Ireland': '🇮🇪', 'Austria': '🇦🇹', 'Hungary': '🇭🇺', 'Czechia': '🇨🇿',
    'Slovakia': '🇸🇰', 'Romania': '🇷🇴', 'Bulgaria': '🇧🇬', 'Greece': '🇬🇷',
    'South Africa': '🇿🇦', 'China PR': '🇨🇳', 'India': '🇮🇳', 'Jordan': '🇯🇴',
    'DR Congo': '🇨🇩', 'Georgia': '🇬🇪', 'Slovenia': '🇸🇮', 'Albania': '🇦🇱',
    'Serbia': '🇷🇸', 'Finland': '🇫🇮', 'Iceland': '🇮🇸', 'Yugoslavia': '🏳️',
    'Bolivia': '🇧🇴', 'Paraguay': '🇵🇾', 'Venezuela': '🇻🇪',
    'Haiti': '🇭🇹', 'Curaçao': '🇨🇼', 'Ivory Coast': '🇨🇮', 'Cape Verde': '🇨🇻',
    'Uzbekistan': '🇺🇿', 'USA': '🇺🇸',
    'Bosnia': '🇧🇦', 'Bosnia and Herzegovina': '🇧🇦',
    'Türkiye': '🇹🇷', 'Cabo Verde': '🇨🇻', 'Iraq': '🇮🇶', 'Czech Republic': '🇨🇿'
}

# Predefined groups A to L (48 teams total)
PREDEFINED_GROUPS = {
    'A': ['Mexico', 'South Africa', 'South Korea', 'Czechia'],
    'B': ['Canada', 'Bosnia', 'Qatar', 'Switzerland'],
    'C': ['Brazil', 'Morocco', 'Haiti', 'Scotland'],
    'D': ['United States', 'Paraguay', 'Australia', 'Türkiye'],
    'E': ['Germany', 'Curaçao', 'Ivory Coast', 'Ecuador'],
    'F': ['Netherlands', 'Japan', 'Sweden', 'Tunisia'],
    'G': ['Belgium', 'Egypt', 'Iran', 'New Zealand'],
    'H': ['Spain', 'Cabo Verde', 'Saudi Arabia', 'Uruguay'],
    'I': ['France', 'Senegal', 'Iraq', 'Norway'],
    'J': ['Argentina', 'Algeria', 'Austria', 'Jordan'],
    'K': ['Portugal', 'DR Congo', 'Uzbekistan', 'Colombia'],
    'L': ['England', 'Croatia', 'Ghana', 'Panama']
}

def get_flag(team):
    return FLAGS.get(team, '🏳️')

# Load model assets
@st.cache_resource
def load_assets():
    assets_path = 'data/model_assets.pkl'
    if not os.path.exists(assets_path):
        st.error(f"Model assets not found at {assets_path}. Please run `src/model_trainer.py` first.")
        st.stop()
    try:
        with open(assets_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Failed to load model assets: {e}")
        st.stop()

assets = load_assets()
model_coef = assets['model_coef']
model_intercept = assets['model_intercept']
latest_elos = assets['latest_elos']
latest_history = assets['latest_history']
elo_history = assets['elo_history']
all_teams = assets['all_teams']
feature_importances = assets['feature_importances']

# Get active teams since 2022 to exclude historical ones
@st.cache_data
def get_active_teams():
    df = pd.read_csv('data/results.csv')
    df['date'] = pd.to_datetime(df['date'])
    active = set(df[df['date'] >= '2022-01-01']['home_team']).union(
        set(df[df['date'] >= '2022-01-01']['away_team'])
    )
    return sorted([t for t in all_teams if t in active])

active_teams = get_active_teams()

# Mappings for team names to fit dataset keys
def resolve_team_key(team):
    synonyms = {
        'USA': 'United States',
        'Curaçao': 'Cura\xe7ao',
        'Curacao': 'Cura\xe7ao',
        'Czechia': 'Czech Republic',
        'Bosnia': 'Bosnia and Herzegovina',
        'Türkiye': 'Turkey',
        'Cabo Verde': 'Cape Verde'
    }
    return synonyms.get(team, team)

def get_team_elo(team):
    mapped = resolve_team_key(team)
    if mapped in latest_elos:
        return latest_elos[mapped]
    return 1650.0  # Default for playoffs

def get_form_stats(team):
    mapped = resolve_team_key(team)
    h = latest_history.get(mapped, [])
    if len(h) > 0:
        scored = np.mean([x[0] for x in h])
        conceded = np.mean([x[1] for x in h])
    else:
        scored, conceded = 1.2, 1.2
    return scored, conceded

def predict_match_probs(team_a, team_b, neutral=True):
    h_elo = get_team_elo(team_a)
    a_elo = get_team_elo(team_b)
    elo_diff = h_elo - a_elo
    
    h_scored, h_conceded = get_form_stats(team_a)
    a_scored, a_conceded = get_form_stats(team_b)
    
    # [home_elo, away_elo, elo_diff, neutral, home_scored_avg, home_conceded_avg, away_scored_avg, away_conceded_avg]
    features = np.array([[h_elo, a_elo, elo_diff, int(neutral), 
                          h_scored, h_conceded, a_scored, a_conceded]])
    
    # Simple Logistic Regression forward pass using numpy
    scores = np.dot(features, model_coef.T) + model_intercept
    # Softmax
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    probs = (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[0]
    return probs

def simulate_match(team_a, team_b, neutral=True):
    probs = predict_match_probs(team_a, team_b, neutral)
    
    # Sample outcome: 0 = Away Win, 1 = Draw, 2 = Home Win
    outcome = np.random.choice([0, 1, 2], p=probs)
    
    h_elo = get_team_elo(team_a)
    a_elo = get_team_elo(team_b)
    elo_diff = h_elo - a_elo
    
    h_scored, h_conceded = get_form_stats(team_a)
    a_scored, a_conceded = get_form_stats(team_b)
    
    # Adjust expected goals based on Elo diff
    G_h = h_scored * 0.6 + a_conceded * 0.4 + (elo_diff / 400.0) * 0.5
    G_a = a_scored * 0.6 + h_conceded * 0.4 - (elo_diff / 400.0) * 0.5
    
    G_h = max(0.4, min(3.5, G_h))
    G_a = max(0.4, min(3.5, G_a))
    
    if not neutral:
        G_h += 0.2
        G_a = max(0.2, G_a - 0.1)
        
    h_score, a_score = 0, 0
    # Try up to 50 times to get a scoreline matching the sampled outcome
    for _ in range(50):
        h_s = np.random.poisson(G_h)
        a_s = np.random.poisson(G_a)
        if outcome == 2 and h_s > a_s:
            h_score, a_score = h_s, a_s
            break
        elif outcome == 0 and h_s < a_s:
            h_score, a_score = h_s, a_s
            break
        elif outcome == 1 and h_s == a_s:
            h_score, a_score = h_s, a_s
            break
    else:
        # Fallback
        if outcome == 2:
            h_score, a_score = 2, 1
        elif outcome == 0:
            h_score, a_score = 1, 2
        else:
            h_score, a_score = 1, 1
            
    return h_score, a_score, outcome, probs

def simulate_knockout_match(team_a, team_b):
    h_score, a_score, outcome, probs = simulate_match(team_a, team_b, neutral=True)
    
    # Knockout matches cannot end in a draw
    if outcome == 1:
        p_a = probs[2]
        p_b = probs[0]
        if p_a + p_b == 0:
            p_a, p_b = 0.5, 0.5
        else:
            tot = p_a + p_b
            p_a /= tot
            p_b /= tot
            
        winner_idx = np.random.choice([2, 0], p=[p_a, p_b])
        pen_a = np.random.choice([3, 4, 5])
        
        if winner_idx == 2:
            winner = team_a
            score_str = f"{h_score}-{a_score} (ET) ({pen_a}-{pen_a - random.randint(1,2)} pen)"
        else:
            winner = team_b
            score_str = f"{h_score}-{a_score} (ET) ({pen_a - random.randint(1,2)}-{pen_a} pen)"
            
        return winner, score_str, h_score, a_score
    elif outcome == 2:
        return team_a, f"{h_score}-{a_score}", h_score, a_score
    else:
        return team_b, f"{h_score}-{a_score}", h_score, a_score

# Main Header
st.title("🏆 FIFA World Cup Outcome Prediction System ⚽")
st.markdown("Predict international football matches and simulate a full World Cup using machine learning trained on historical results.")

# Tab setup
tabs = st.tabs(["🔮 Match Predictor", "🏟️ World Cup Simulator", "📊 Analytics & Elo Explorer"])

# -----------------
# TAB 1: Match Predictor
# -----------------
with tabs[0]:
    st.header("🔮 Custom Match Predictor")
    st.markdown("Choose two international teams and simulate a custom match-up using the trained Gradient Boosting model.")
    
    col1, col_vs, col2 = st.columns([5, 2, 5])
    
    # Setup team options for dropdown (include predefined groups teams so everything is accessible)
    predefined_teams = set()
    for teams in PREDEFINED_GROUPS.values():
        predefined_teams.update(teams)
    predictor_team_list = sorted(list(set(active_teams).union(predefined_teams)))
    
    default_home = "Argentina" if "Argentina" in predictor_team_list else predictor_team_list[0]
    default_away = "Brazil" if "Brazil" in predictor_team_list else predictor_team_list[min(1, len(predictor_team_list)-1)]
    
    with col1:
        home_team = st.selectbox(
            "Select Home Team",
            predictor_team_list,
            index=predictor_team_list.index(default_home),
            format_func=lambda x: f"{get_flag(x)} {x}",
            key="home_predictor_select"
        )
        
        # Display home team card
        h_elo = get_team_elo(home_team)
        h_scored, h_conceded = get_form_stats(home_team)
        
        st.markdown(f"""
        <div class="metric-card team-card-home">
            <span style='font-size: 60px;'>{get_flag(home_team)}</span>
            <h2>{home_team}</h2>
            <p style='color: #ffd700; font-size: 20px; font-weight: bold;'>Elo Rating: {h_elo:.1f}</p>
            <hr style='border-color: rgba(255,255,255,0.05);'>
            <div style='display: flex; justify-content: space-around;'>
                <div>
                    <span style='color: #2e8b57; font-weight: bold;'>{h_scored:.2f}</span><br>
                    <small style='color: #b0c4de;'>Scored Avg</small>
                </div>
                <div>
                    <span style='color: #b22222; font-weight: bold;'>{h_conceded:.2f}</span><br>
                    <small style='color: #b0c4de;'>Conceded Avg</small>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_vs:
        st.markdown("<div style='height: 100px;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='vs-text' style='text-align: center;'>VS</div>", unsafe_allow_html=True)
        st.markdown("<div style='height: 50px;'></div>", unsafe_allow_html=True)
        neutral_venue = st.checkbox("Neutral Venue", value=False, help="In non-neutral matches, the home team gets an Elo advantage of +100 points.")
        
    with col2:
        away_team = st.selectbox(
            "Select Away Team",
            predictor_team_list,
            index=predictor_team_list.index(default_away),
            format_func=lambda x: f"{get_flag(x)} {x}",
            key="away_predictor_select"
        )
        
        # Display away team card
        a_elo = get_team_elo(away_team)
        a_scored, a_conceded = get_form_stats(away_team)
        
        st.markdown(f"""
        <div class="metric-card team-card-away">
            <span style='font-size: 60px;'>{get_flag(away_team)}</span>
            <h2>{away_team}</h2>
            <p style='color: #ffd700; font-size: 20px; font-weight: bold;'>Elo Rating: {a_elo:.1f}</p>
            <hr style='border-color: rgba(255,255,255,0.05);'>
            <div style='display: flex; justify-content: space-around;'>
                <div>
                    <span style='color: #2e8b57; font-weight: bold;'>{a_scored:.2f}</span><br>
                    <small style='color: #b0c4de;'>Scored Avg</small>
                </div>
                <div>
                    <span style='color: #b22222; font-weight: bold;'>{a_conceded:.2f}</span><br>
                    <small style='color: #b0c4de;'>Conceded Avg</small>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if home_team == away_team:
        st.warning("Please select two different teams for prediction.")
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict Match Outcome", key="predict_match_button")
        
        if predict_btn:
            # Predict
            probs = predict_match_probs(home_team, away_team, neutral_venue)
            p_away, p_draw, p_home = probs[0] * 100, probs[1] * 100, probs[2] * 100
            
            # Display prediction bars
            st.markdown(f"### Prediction Probabilities")
            st.markdown(f"""
            <div class='prob-container'>
                <div class='prob-bar-home' style='width: {p_home}%;'>{p_home:.1f}%</div>
                <div class='prob-bar-draw' style='width: {p_draw}%;'>{p_draw:.1f}%</div>
                <div class='prob-bar-away' style='width: {p_away}%;'>{p_away:.1f}%</div>
            </div>
            <div style='display: flex; justify-content: space-between; padding: 0 10px;'>
                <span style='color: #2e8b57; font-weight: bold;'>{get_flag(home_team)} {home_team} Win</span>
                <span style='color: #556b2f; font-weight: bold;'>Draw</span>
                <span style='color: #b22222; font-weight: bold;'>{get_flag(away_team)} {away_team} Win</span>
            </div>
            """, unsafe_allow_html=True)
            
            # Run simulation
            h_score, a_score, outcome, _ = simulate_match(home_team, away_team, neutral_venue)
            
            # Outcome badge / commentary
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("🏟️ Match Simulation Result")
            
            col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
            with col_res2:
                st.markdown(f"""
                <div class='metric-card' style='background: rgba(255, 215, 0, 0.05); border-color: rgba(255, 215, 0, 0.3);'>
                    <div style='display: flex; justify-content: space-around; align-items: center;'>
                        <div style='font-size: 24px; font-weight: bold;'>
                            {get_flag(home_team)} {home_team}
                        </div>
                        <div style='font-size: 54px; font-weight: 900; color: #ffd700;'>
                            {h_score} - {a_score}
                        </div>
                        <div style='font-size: 24px; font-weight: bold;'>
                            {away_team} {get_flag(away_team)}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Analytical commentary
            elo_diff = abs(h_elo - a_elo)
            favorite = home_team if h_elo > a_elo else away_team
            underdog = away_team if h_elo > a_elo else home_team
            
            commentary = ""
            if elo_diff < 50:
                commentary += f"This is an extremely close match! The two teams are separated by just {elo_diff:.1f} Elo points. "
            else:
                commentary += f"{favorite} is the favorite in this match-up, carrying a {elo_diff:.1f} Elo rating advantage over {underdog}. "
                
            if not neutral_venue:
                commentary += f"{home_team} will enjoy the home-field advantage which adds to their probability of winning. "
            else:
                commentary += "The neutral venue neutralizes any home crowd advantage, leveling the playing field. "
                
            h_scored_avg, h_conceded_avg = get_form_stats(home_team)
            a_scored_avg, a_conceded_avg = get_form_stats(away_team)
            
            commentary += f"Recent form shows {home_team} scoring an average of {h_scored_avg:.1f} goals, while {away_team} scores {a_scored_avg:.1f} goals."
            
            st.info(f"**Model Analysis:** {commentary}")

# -----------------
# TAB 2: World Cup Simulator (48 Teams - Predefined Groups)
# -----------------
with tabs[1]:
    st.header("🏟️ 48-Team World Cup Simulator")
    st.markdown("Predefined groups for the 2026 World Cup (Groups A to L). Top 2 from each group + 8 best 3rd-placed teams advance to the Round of 32 knockout bracket.")
    
    # Initialize session state for simulator
    if 'sim_step' not in st.session_state:
        st.session_state.sim_step = 0
        
    # Reset button
    if st.session_state.sim_step > 0:
        if st.button("🔄 Reset Tournament", key="reset_simulator_btn"):
            st.session_state.sim_step = 0
            states_to_clear = ['groups', 'group_stands', 'group_matches', 'knockout_stage']
            for s in states_to_clear:
                if s in st.session_state:
                    del st.session_state[s]
            st.rerun()

    # Step 0: Display Predefined Groups Setup
    if st.session_state.sim_step == 0:
        st.subheader("Official World Cup 2026 Groupings (Predefined)")
        
        # Display groups in 4 columns
        cols = st.columns(4)
        group_keys = sorted(list(PREDEFINED_GROUPS.keys()))
        for idx, gk in enumerate(group_keys):
            col_idx = idx % 4
            with cols[col_idx]:
                st.markdown(f"### Group {gk}")
                for t in PREDEFINED_GROUPS[gk]:
                    st.write(f"- {get_flag(t)} **{t}** (`{get_team_elo(t):.0f}`)")
                    
        st.markdown("<br>", unsafe_allow_html=True)
        setup_btn = st.button("🏟️ Initialize Tournament")
        
        if setup_btn:
            st.session_state.groups = PREDEFINED_GROUPS
            
            # Initialize Group Standings
            group_stands = {}
            for gk, teams in PREDEFINED_GROUPS.items():
                group_stands[gk] = []
                for team in teams:
                    group_stands[gk].append({
                        'team': team, 'pts': 0, 'w': 0, 'd': 0, 'l': 0,
                        'gf': 0, 'ga': 0, 'gd': 0
                    })
            st.session_state.group_stands = group_stands
            st.session_state.group_matches = []
            st.session_state.sim_step = 1
            st.rerun()
            
    # Step 1: Ready to Simulate Group Stage
    elif st.session_state.sim_step == 1:
        st.subheader("Groups Configured")
        st.markdown("All 12 groups are set up. Click below to simulate the Group Stage matches.")
        
        cols = st.columns(4)
        group_keys = sorted(list(st.session_state.groups.keys()))
        for idx, gk in enumerate(group_keys):
            col_idx = idx % 4
            with cols[col_idx]:
                st.markdown(f"### Group {gk}")
                for i, t in enumerate(st.session_state.groups[gk]):
                    st.write(f"{i+1}. {get_flag(t)} {t} (`{get_team_elo(t):.0f}`)")
                    
        st.markdown("<br>", unsafe_allow_html=True)
        sim_groups = st.button("⚽ Simulate Group Stage")
        
        if sim_groups:
            matches_log = []
            group_stands = st.session_state.group_stands
            
            for gk, teams in st.session_state.groups.items():
                # Round-robin pairings (4 teams = 6 matches)
                pairings = [
                    (teams[0], teams[1]), (teams[2], teams[3]),
                    (teams[0], teams[2]), (teams[1], teams[3]),
                    (teams[0], teams[3]), (teams[1], teams[2])
                ]
                
                for ta, tb in pairings:
                    h_score, a_score, outcome, _ = simulate_match(ta, tb, neutral=True)
                    matches_log.append({
                        'group': gk, 'team_a': ta, 'team_b': tb,
                        'score_a': h_score, 'score_b': a_score
                    })
                    
                    # Update stats
                    da = next(item for item in group_stands[gk] if item['team'] == ta)
                    db = next(item for item in group_stands[gk] if item['team'] == tb)
                    
                    da['gf'] += h_score
                    da['ga'] += a_score
                    da['gd'] = da['gf'] - da['ga']
                    
                    db['gf'] += a_score
                    db['ga'] += h_score
                    db['gd'] = db['gf'] - db['ga']
                    
                    if outcome == 2:
                        da['pts'] += 3
                        da['w'] += 1
                        db['l'] += 1
                    elif outcome == 0:
                        db['pts'] += 3
                        db['w'] += 1
                        da['l'] += 1
                    else:
                        da['pts'] += 1
                        da['d'] += 1
                        db['pts'] += 1
                        db['d'] += 1
                        
                # Sort group: pts -> gd -> gf
                group_stands[gk] = sorted(
                    group_stands[gk],
                    key=lambda x: (x['pts'], x['gd'], x['gf']),
                    reverse=True
                )
                
            st.session_state.group_stands = group_stands
            st.session_state.group_matches = matches_log
            st.session_state.sim_step = 2
            st.rerun()
            
    # Step 2: Group Stage Simulated, Knockout Stage Setup
    elif st.session_state.sim_step == 2:
        st.subheader("Group Stage Standings")
        
        # Display 12 groups in 4 columns of 3
        cols = st.columns(4)
        group_keys = sorted(list(st.session_state.groups.keys()))
        for idx, gk in enumerate(group_keys):
            col_idx = idx % 4
            with cols[col_idx]:
                st.markdown(f"### Group {gk}")
                standings = st.session_state.group_stands[gk]
                
                table_html = f"""
                <table class='group-table'>
                    <thead>
                        <tr>
                            <th>Pos</th>
                            <th>Team</th>
                            <th>P</th>
                            <th>GD</th>
                            <th>Pts</th>
                        </tr>
                    </thead>
                    <tbody>
                """
                for i, row in enumerate(standings):
                    team = row['team']
                    pts = row['pts']
                    gd = row['gd']
                    gp = row['w'] + row['d'] + row['l']
                    bold = "font-weight: bold; color: #ffd700;" if i < 2 else ""
                    table_html += f"""
                        <tr style='{bold}'>
                            <td>{i+1}</td>
                            <td>{get_flag(team)} {team}</td>
                            <td>{gp}</td>
                            <td>{gd:+}</td>
                            <td>{pts}</td>
                        </tr>
                    """
                table_html += "</tbody></table>"
                st.markdown(table_html, unsafe_allow_html=True)
                
        # Group Matches Log Expander
        with st.expander("🔍 View All Group Stage Scores"):
            for gk in group_keys:
                st.markdown(f"**Group {gk} Matches**")
                g_matches = [m for m in st.session_state.group_matches if m['group'] == gk]
                for m in g_matches:
                    st.write(f"{get_flag(m['team_a'])} {m['team_a']}  **{m['score_a']} - {m['score_b']}**  {m['team_b']} {get_flag(m['team_b'])}")

        # Calculate best third-placed teams
        third_placed = []
        for gk in group_keys:
            r = st.session_state.group_stands[gk][2] # Index 2 is third place
            third_placed.append({
                'team': r['team'], 'pts': r['pts'], 'gd': r['gd'], 'gf': r['gf'], 'group': gk
            })
            
        # Sort third placed
        third_placed = sorted(third_placed, key=lambda x: (x['pts'], x['gd'], x['gf']), reverse=True)
        best_8_third = third_placed[:8]
        
        # Display Best 3rd Table
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("3rd-Placed Teams Leaderboard")
        st.markdown("The top 8 third-placed teams advance to the Round of 32.")
        
        col_third1, col_third2 = st.columns([7, 5])
        with col_third1:
            third_html = """
            <table class='group-table' style='max-width: 600px;'>
                <thead>
                    <tr>
                        <th>Pos</th>
                        <th>Team (Group)</th>
                        <th>GD</th>
                        <th>Pts</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
            """
            for i, r in enumerate(third_placed):
                bold = "font-weight: bold; color: #ffd700;" if i < 8 else "color: #94a3b8;"
                status = "Qualified" if i < 8 else "Eliminated"
                third_html += f"""
                    <tr style='{bold}'>
                        <td>{i+1}</td>
                        <td>{get_flag(r['team'])} {r['team']} (Grp {r['group']})</td>
                        <td>{r['gd']:+}</td>
                        <td>{r['pts']}</td>
                        <td>{status}</td>
                    </tr>
                """
            third_html += "</tbody></table>"
            st.markdown(third_html, unsafe_allow_html=True)
            
        st.markdown("<br><hr>", unsafe_allow_html=True)
        st.subheader("Round of 32 Knockout Matchups")
        
        # Generate deterministic matchups avoiding group collisions
        # Seeds: 12 Winners + 4 Top Runners-up (A, B, C, D)
        seeds = []
        for gk in group_keys:
            seeds.append((st.session_state.group_stands[gk][0]['team'], gk))
        for gk in ['A', 'B', 'C', 'D']:
            seeds.append((st.session_state.group_stands[gk][1]['team'], gk))
            
        # Unseeded: Remaining 8 Runners-up + 8 Best Third-placed
        unseeded = []
        for gk in ['E', 'F', 'G', 'H', 'I', 'J', 'K', 'L']:
            unseeded.append((st.session_state.group_stands[gk][1]['team'], gk))
        for item in best_8_third:
            unseeded.append((item['team'], item['group']))
            
        # Match them ensuring no group collision
        r32_matchups = []
        unseeded_copy = list(unseeded)
        for i in range(16):
            s_team, s_group = seeds[i]
            match_idx = -1
            for j in range(len(unseeded_copy)):
                u_team, u_group = unseeded_copy[j]
                if s_group != u_group:
                    match_idx = j
                    break
            if match_idx == -1:
                match_idx = 0  # Fallback
            u_team, u_group = unseeded_copy.pop(match_idx)
            r32_matchups.append((s_team, u_team))
            
        # Save matchups in session state for simulation
        st.session_state.r32_matchups = r32_matchups
        
        # Show R32 matches
        cols_r32 = st.columns(4)
        for i, (t1, t2) in enumerate(r32_matchups):
            c_idx = i % 4
            cols_r32[c_idx].markdown(f"""
            <div class='bracket-match'>
                <div style='color: #ffd700; font-size:11px; margin-bottom:2px;'>Match {i+1}</div>
                <div>{get_flag(t1)} {t1}</div>
                <div style='color: #ffd700; font-size:9px;'>vs</div>
                <div>{get_flag(t2)} {t2}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        sim_ko = st.button("🏆 Simulate Knockout Bracket", key="sim_ko_btn")
        
        if sim_ko:
            # Simulate R32
            r32_results = []
            for t1, t2 in st.session_state.r32_matchups:
                winner, score_str, _, _ = simulate_knockout_match(t1, t2)
                r32_results.append({'team_a': t1, 'team_b': t2, 'winner': winner, 'score': score_str})
                
            # R16 Matchups (16 winners -> 8 matches)
            r16_results = []
            r16_pairings = []
            for i in range(0, 16, 2):
                r16_pairings.append((r32_results[i]['winner'], r32_results[i+1]['winner']))
                
            # Simulate R16
            for t1, t2 in r16_pairings:
                winner, score_str, _, _ = simulate_knockout_match(t1, t2)
                r16_results.append({'team_a': t1, 'team_b': t2, 'winner': winner, 'score': score_str})
                
            # QF Matchups (8 winners -> 4 matches)
            qf_results = []
            qf_pairings = []
            for i in range(0, 8, 2):
                qf_pairings.append((r16_results[i]['winner'], r16_results[i+1]['winner']))
                
            # Simulate QF
            for t1, t2 in qf_pairings:
                winner, score_str, _, _ = simulate_knockout_match(t1, t2)
                qf_results.append({'team_a': t1, 'team_b': t2, 'winner': winner, 'score': score_str})
                
            # SF Matchups (4 winners -> 2 matches)
            sf_results = []
            sf_pairings = [
                (qf_results[0]['winner'], qf_results[1]['winner']),
                (qf_results[2]['winner'], qf_results[3]['winner'])
            ]
            
            # Simulate SF
            for t1, t2 in sf_pairings:
                winner, score_str, _, _ = simulate_knockout_match(t1, t2)
                sf_results.append({'team_a': t1, 'team_b': t2, 'winner': winner, 'score': score_str})
                
            # Final Matchup
            f_team_a = sf_results[0]['winner']
            f_team_b = sf_results[1]['winner']
            champion, f_score_str, _, _ = simulate_knockout_match(f_team_a, f_team_b)
            
            st.session_state.knockout_stage = {
                'round_of_32': r32_results,
                'round_of_16': r16_results,
                'quarterfinals': qf_results,
                'semifinals': sf_results,
                'final': {'team_a': f_team_a, 'team_b': f_team_b, 'winner': champion, 'score': f_score_str},
                'champion': champion
            }
            st.session_state.sim_step = 3
            st.rerun()

    # Step 3: Tournament Complete. Display bracket and winner
    elif st.session_state.sim_step == 3:
        ko = st.session_state.knockout_stage
        
        # Display Champion Header
        st.markdown(f"""
        <div class='metric-card' style='background: radial-gradient(circle, rgba(255, 215, 0, 0.15) 0%, rgba(11, 17, 30, 0.3) 100%); border: 2px solid #ffd700; margin-bottom: 30px;'>
            <span style='font-size: 80px;'>🏆</span>
            <h1 style='color: #ffd700; margin: 10px 0;'>WORLD CUP CHAMPION</h1>
            <h1 style='font-size: 50px; text-transform: uppercase;'>{get_flag(ko['champion'])} {ko['champion']}</h1>
            <p style='color: #b0c4de;'>Model Elo Rating: {get_team_elo(ko['champion']):.1f}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.balloons()
        
        # Display 5 Columns bracket
        st.subheader("🏟️ Knockout Bracket Outcomes")
        
        col_r32, col_r16, col_qf, col_sf, col_f = st.columns(5)
        
        with col_r32:
            st.markdown("### Round of 32")
            for idx, m in enumerate(ko['round_of_32']):
                w_bold_a = "bracket-winner" if m['winner'] == m['team_a'] else ""
                w_bold_b = "bracket-winner" if m['winner'] == m['team_b'] else ""
                st.markdown(f"""
                <div class='bracket-match'>
                    <div style='font-size: 10px; color:#b0c4de;'>M{idx+1}</div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_a}'>{get_flag(m['team_a'])} {m['team_a']}</span>
                    </div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_b}'>{get_flag(m['team_b'])} {m['team_b']}</span>
                        <span class='bracket-score'>{m['score']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        with col_r16:
            st.markdown("### Round of 16")
            for idx, m in enumerate(ko['round_of_16']):
                w_bold_a = "bracket-winner" if m['winner'] == m['team_a'] else ""
                w_bold_b = "bracket-winner" if m['winner'] == m['team_b'] else ""
                st.markdown(f"""
                <div class='bracket-match' style='margin-top: {40 if idx > 0 else 10}px;'>
                    <div style='font-size: 10px; color:#b0c4de;'>R16 M{idx+1}</div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_a}'>{get_flag(m['team_a'])} {m['team_a']}</span>
                    </div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_b}'>{get_flag(m['team_b'])} {m['team_b']}</span>
                        <span class='bracket-score'>{m['score']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        with col_qf:
            st.markdown("### Quarterfinals")
            for idx, m in enumerate(ko['quarterfinals']):
                w_bold_a = "bracket-winner" if m['winner'] == m['team_a'] else ""
                w_bold_b = "bracket-winner" if m['winner'] == m['team_b'] else ""
                st.markdown(f"""
                <div class='bracket-match' style='margin-top: {100 if idx > 0 else 40}px;'>
                    <div style='font-size: 10px; color:#b0c4de;'>QF M{idx+1}</div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_a}'>{get_flag(m['team_a'])} {m['team_a']}</span>
                    </div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_b}'>{get_flag(m['team_b'])} {m['team_b']}</span>
                        <span class='bracket-score'>{m['score']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        with col_sf:
            st.markdown("### Semifinals")
            for idx, m in enumerate(ko['semifinals']):
                w_bold_a = "bracket-winner" if m['winner'] == m['team_a'] else ""
                w_bold_b = "bracket-winner" if m['winner'] == m['team_b'] else ""
                st.markdown(f"""
                <div class='bracket-match' style='margin-top: {220 if idx > 0 else 100}px;'>
                    <div style='font-size: 10px; color:#b0c4de;'>SF M{idx+1}</div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_a}'>{get_flag(m['team_a'])} {m['team_a']}</span>
                    </div>
                    <div class='bracket-team-row'>
                        <span class='{w_bold_b}'>{get_flag(m['team_b'])} {m['team_b']}</span>
                        <span class='bracket-score'>{m['score']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        with col_f:
            st.markdown("### Grand Final")
            m = ko['final']
            w_bold_a = "bracket-winner" if m['winner'] == m['team_a'] else ""
            w_bold_b = "bracket-winner" if m['winner'] == m['team_b'] else ""
            st.markdown(f"""
            <div class='bracket-match' style='margin-top: 240px; border: 1.5px dashed #ffd700;'>
                <div style='font-size: 10px; color:#ffd700; font-weight:bold;'>🏆 Grand Final 🏆</div>
                <div class='bracket-team-row'>
                    <span class='{w_bold_a}'>{get_flag(m['team_a'])} {m['team_a']}</span>
                </div>
                <div class='bracket-team-row'>
                    <span class='{w_bold_b}'>{get_flag(m['team_b'])} {m['team_b']}</span>
                    <span class='bracket-score'>{m['score']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# -----------------
# TAB 3: Analytics & Elo Explorer
# -----------------
with tabs[2]:
    st.header("📊 Analytics & Elo Explorer")
    st.markdown("Inspect Elo ratings, team histories, and the predictive factors behind the machine learning model.")
    
    col_an1, col_an2 = st.columns([5, 7])
    
    with col_an1:
        st.subheader("🌍 World Elo Leaderboard (Top 25)")
        rankings = sorted([(t, e) for t, e in latest_elos.items() if t in active_teams], key=lambda x: x[1], reverse=True)
        
        ranks_data = []
        for rank, (team, elo) in enumerate(rankings[:25]):
            scored, conceded = get_form_stats(team)
            ranks_data.append({
                'Rank': rank + 1,
                'Flag': get_flag(team),
                'Team Name': team,
                'Elo Rating': f"{elo:.1f}",
                'Scored (Last 5)': f"{scored:.2f}",
                'Conceded (Last 5)': f"{conceded:.2f}"
            })
        st.dataframe(pd.DataFrame(ranks_data), use_container_width=True, hide_index=True)
        
    with col_an2:
        st.subheader("📈 Elo Trajectory Comparison")
        st.markdown("Select one or more active teams to plot and compare their historical Elo rating trajectory.")
        
        selected_plot_teams = st.multiselect(
            "Select teams to compare:",
            active_teams,
            default=["Spain", "Argentina", "Brazil", "France"][:min(4, len(active_teams))]
        )
        
        if selected_plot_teams:
            fig, ax = plt.subplots(figsize=(10, 6.2))
            
            # Styling plots to fit premium dark theme
            fig.patch.set_facecolor('#0b111e')
            ax.set_facecolor('#0f172a')
            
            ax.spines['bottom'].set_color('#334155')
            ax.spines['top'].set_color('#334155')
            ax.spines['right'].set_color('#334155')
            ax.spines['left'].set_color('#334155')
            
            ax.tick_params(colors='#94a3b8', which='both', labelsize=10)
            ax.yaxis.label.set_color('#94a3b8')
            ax.xaxis.label.set_color('#94a3b8')
            ax.title.set_color('#ffffff')
            
            for team in selected_plot_teams:
                history = elo_history.get(team, [])
                if history:
                    dates = [pd.to_datetime(d) for d, e in history]
                    ratings = [e for d, e in history]
                    ax.plot(dates, ratings, label=f"{get_flag(team)} {team}", linewidth=2.5)
            
            ax.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#ffffff', loc='best', fontsize=10)
            ax.grid(True, color='#334155', linestyle='--', alpha=0.5)
            ax.set_title("Historical Elo Trajectory", fontsize=14, fontweight='bold', pad=15)
            ax.set_xlabel("Year", fontsize=11, labelpad=10)
            ax.set_ylabel("Elo Rating", fontsize=11, labelpad=10)
            
            st.pyplot(fig)
        else:
            st.info("Please select at least one team to view the Elo trajectory chart.")
            
    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.subheader("🧠 Model Feature Importance")
    st.markdown("This chart shows the predictive value of each input feature based on permutation importance on the test set.")
    
    # Sort feature importances
    sorted_importances = sorted(feature_importances.items(), key=lambda x: x[1], reverse=False)
    features_labels = [x[0] for x in sorted_importances]
    importances_vals = [x[1] for x in sorted_importances]
    
    readable_map = {
        'home_elo': 'Home Elo Rating',
        'away_elo': 'Away Elo Rating',
        'elo_diff': 'Elo Difference (Home - Away)',
        'neutral': 'Neutral Venue (0/1)',
        'home_scored_avg': 'Home Avg Goals Scored',
        'home_conceded_avg': 'Home Avg Goals Conceded',
        'away_scored_avg': 'Away Avg Goals Scored',
        'away_conceded_avg': 'Away Avg Goals Conceded'
    }
    readable_labels = [readable_map.get(f, f) for f in features_labels]
    
    fig_imp, ax_imp = plt.subplots(figsize=(10, 4.5))
    fig_imp.patch.set_facecolor('#0b111e')
    ax_imp.set_facecolor('#0f172a')
    
    ax_imp.spines['bottom'].set_color('#334155')
    ax_imp.spines['top'].set_color('#334155')
    ax_imp.spines['right'].set_color('#334155')
    ax_imp.spines['left'].set_color('#334155')
    
    ax_imp.tick_params(colors='#94a3b8', which='both', labelsize=10)
    ax_imp.xaxis.label.set_color('#94a3b8')
    ax_imp.title.set_color('#ffffff')
    
    bars = ax_imp.barh(readable_labels, importances_vals, color='#ffd700', edgecolor='#c5a000', height=0.6)
    ax_imp.grid(True, color='#334155', linestyle='--', alpha=0.5, axis='x')
    
    for bar in bars:
        width = bar.get_width()
        ax_imp.text(
            width + 0.002 if width >= 0 else width - 0.015,
            bar.get_y() + bar.get_height()/2,
            f"{width:.4f}",
            va='center',
            ha='left' if width >= 0 else 'right',
            color='#ffffff',
            fontsize=9
        )
        
    ax_imp.set_title("Permutation Feature Importance (on Test Set)", fontsize=13, fontweight='bold', pad=15)
    ax_imp.set_xlabel("Mean Accuracy Decrease", fontsize=11, labelpad=10)
    
    st.pyplot(fig_imp)
