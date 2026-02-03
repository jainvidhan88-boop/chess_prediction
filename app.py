import streamlit as st
import requests
import numpy as np
import joblib
import plotly.express as px

# CONFIG
BUNDLE_FILE = 'bundled_chess.joblib'
MODEL_ACCURACY = 78  # % accuracy from your training

st.set_page_config(
    page_title="Chess Win Predictor",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean dark theme
st.markdown("""
    <style>
    .main {background-color: #0e1117;}
    h1, h2, h3 {color: #00d4ff !important;}
    .stButton > button {background-color: #00d4ff; color: #000; font-weight: bold; border-radius: 10px;}
    .stButton > button:hover {background-color: #00b3d9;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# Page selection
page = st.sidebar.selectbox("Go to", ["Predictor", "How to Use & Terms Explained"])

if page == "Predictor":
    # Load model
    @st.cache_resource
    def load_model():
        try:
            bundle = joblib.load(BUNDLE_FILE)
            return bundle.get('model')
        except:
            st.error("Model load nahi hua!")
            return None

    model = load_model()
    if model is None:
        st.stop()

    st.title("♟️ Chess Win Predictor")
    st.markdown("Choose players & settings → get White's win probability using XGBoost model!")

    # Sidebar inputs
    with st.sidebar:
        st.header("Match Setup")
        white_username = st.text_input("White Player (Lichess Username)", "magnuscarlsen")
        black_username = st.text_input("Black Player (Lichess Username)", "hikaru")
        variant = st.selectbox("Time Control", ["bullet", "blitz", "rapid", "classical"], index=2)

        st.markdown("---")
        st.subheader("Game Settings")
        turns = st.slider("Expected Turns", 20, 200, 80, step=5)
        opening_ply = st.slider("Opening Ply", 0, 50, 20)
        base_time = st.slider("Base Time (seconds)", 60, 1800, 300, step=30)
        increment = st.slider("Increment (seconds)", 0, 30, 2)

        st.markdown("---")
        st.subheader("Opening (Full Name)")

        # Major openings dictionary (update encoded values as per your TargetEncoder)
        opening_options = {
            "A00 - Polish / Orangutan Opening": 0,
            "A04 - Réti Opening": 10,
            "A40 - Queen's Pawn Game": 50,
            "A45 - Indian Defense": 55,
            "B01 - Scandinavian Defense": 100,
            "B20 - Sicilian Defense": 120,
            "B90 - Sicilian Najdorf": 190,
            "C00 - French Defense": 200,
            "C02 - French Advance": 202,
            "C50 - Italian Game": 250,
            "C60 - Ruy Lopez": 260,
            "C70 - Ruy Lopez (Morphy Defense)": 270,
            "D00 - Queen's Pawn Game": 300,
            "D20 - Queen's Gambit Accepted": 320,
            "D30 - Queen's Gambit Declined": 330,
            "D35 - QGD Exchange Variation": 335,
            "E00 - Catalan Opening": 400,
            "E60 - King's Indian Defense": 460,
            "Other / Unknown": 150
        }

        selected_opening = st.selectbox("Select Opening", options=list(opening_options.keys()), index=12)
        eco_encoded = opening_options[selected_opening]
        st.info(f"**{selected_opening}** → Encoded: **{eco_encoded}**")

    # Predict button
    if st.button("Predict Win Probability", type="primary", use_container_width=True):
        with st.spinner("Fetching + Predicting..."):
            white_elo = 1500
            black_elo = 1500
            
            try:
                resp = requests.get(f"https://lichess.org/api/user/{white_username}").json()
                white_elo = resp['perfs'][variant]['rating']
            except:
                pass
            
            try:
                resp = requests.get(f"https://lichess.org/api/user/{black_username}").json()
                black_elo = resp['perfs'][variant]['rating']
            except:
                pass
            
            rating_diff = white_elo - black_elo
            
            input_array = np.array([[
                turns, opening_ply, eco_encoded, base_time, increment, rating_diff, white_elo, black_elo
            ]])
            
            prob_white = model.predict_proba(input_array)[0][1]
            white_pct = round(prob_white * 100, 1)
            other_pct = round(100 - white_pct, 1)
            
            col1, col2 = st.columns(2)
            col1.metric("🤍 White Win Chance", f"{white_pct}%", delta=f"{rating_diff:+} Elo")
            col2.metric("⚫ Black / Draw Chance", f"{other_pct}%")
            
            st.markdown(f"**Opening:** {selected_opening}")
            
            fig = px.pie(values=[white_pct, other_pct], names=['White Wins', 'Black / Draw'],
                         color_discrete_sequence=['#00d4ff', '#ff4b4b'], hole=0.4)
            st.plotly_chart(fig, use_container_width=True)
            
            # Accuracy bar – always shown
            st.markdown("### Model Accuracy")
            st.progress(MODEL_ACCURACY / 100)
            st.caption(f"Model Accuracy: **{MODEL_ACCURACY}%** (tested on validation data)")
            st.info("This means the model correctly predicted the winner in 78 out of 100 games during testing. Higher % = more reliable predictions!")
            
            st.balloons()

    # Sweet footer
    st.markdown("---")

else:  # Help Page
    st.title("How to Use & Chess Terms Explained")
    st.markdown("### Welcome to the Chess Win Predictor Help Page!")
    st.markdown("This app predicts White's win probability based on ratings, game settings, and opening. Here's everything explained simply:")

    with st.expander("How to Use the Predictor"):
        st.markdown("""
        1. Go to **Predictor** from sidebar  
        2. Enter Lichess usernames (e.g. magnuscarlsen, hikaru)  
        3. Choose time control (blitz, rapid, classical etc.)  
        4. Adjust game settings (turns, ply, time etc.)  
        5. Pick an opening from the dropdown (real names like Queen's Gambit Declined)  
        6. Click **Predict Win Probability**  
        → See the chance White wins!
        """)

    with st.expander("What is Ply?"):
        st.markdown("""
        **Ply** = one move by one player.  
        White moves pawn → 1 ply  
        Black replies → 2 ply  
        Opening ply shows how many moves deep into the opening the game is (usually 10–30 common).
        """)

    with st.expander("What is ECO?"):
        st.markdown("""
        **ECO** = Encyclopaedia of Chess Openings codes (A00 to E99).  
        - A00–A99: Flank openings  
        - B00–B99: Semi-open games (Sicilian, French)  
        - C00–C99: Open games (Ruy Lopez, Italian)  
        - D00–D69: Queen's Pawn openings (Queen's Gambit)  
        - E00–E99: Indian Defenses & Flank  
        Dropdown mein full name choose karo – app auto encoded value use karega.
        """)

    with st.expander("Other Terms"):
        st.markdown("""
        - **Turns**: Full moves (White + Black pair). Example: 40 turns = 80 ply.  
        - **Base Time**: Starting clock time in seconds (300 = 5 minutes).  
        - **Increment**: Extra seconds per move (+2 sec/move).  
        - **Rating Diff**: White Elo minus Black Elo (positive = White favorite).  
        """)

    st.markdown("**Tip:** Real Lichess usernames daalo for accurate Elo. Have fun predicting! ♟️")

st.caption("Made with love from Vidhan ♟️")