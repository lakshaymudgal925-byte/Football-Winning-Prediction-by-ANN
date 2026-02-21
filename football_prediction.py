# Football Winner Prediction System using Deep Learning
# Complete implementation with data generation, training, and Streamlit interface

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
import random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="Football Winner Prediction", layout="wide", page_icon="⚽")

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E90FF;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-result {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.2rem;
        margin: 1rem 0;
    }
    .team-stats {
        background: linear-gradient(90deg, #4CAF50, #45a049);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1E90FF;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">⚽ Football Winner Prediction System</h1>', unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Navigation")
option = st.sidebar.selectbox(
    "Choose an option:",
    ["Home", "Generate Data", "Train Model", "Test Model", "Make Predictions", "Team Statistics"]
)

# Football teams data
TEAMS = [
    'Manchester City', 'Arsenal', 'Liverpool', 'Chelsea', 'Manchester United',
    'Tottenham', 'Newcastle', 'Brighton', 'Aston Villa', 'West Ham',
    'Crystal Palace', 'Fulham', 'Brentford', 'Wolves', 'Everton',
    'Nottingham Forest', 'Bournemouth', 'Sheffield United', 'Burnley', 'Luton Town'
]

# Data generation function
def generate_football_data(num_matches=1000):
    """Generate realistic football match data"""
    np.random.seed(42)
    
    # Team ratings (normalized 0-100)
    team_ratings = {
        'Manchester City': 90, 'Arsenal': 85, 'Liverpool': 88, 'Chelsea': 78,
        'Manchester United': 75, 'Tottenham': 72, 'Newcastle': 70, 'Brighton': 68,
        'Aston Villa': 65, 'West Ham': 62, 'Crystal Palace': 58, 'Fulham': 55,
        'Brentford': 52, 'Wolves': 50, 'Everton': 48, 'Nottingham Forest': 45,
        'Bournemouth': 42, 'Sheffield United': 40, 'Burnley': 38, 'Luton Town': 35
    }
    
    data = []
    
    for _ in range(num_matches):
        # Select random teams
        home_team = random.choice(TEAMS)
        away_team = random.choice([team for team in TEAMS if team != home_team])
        
        # Team ratings
        home_rating = team_ratings[home_team]
        away_rating = team_ratings[away_team]
        
        # Home advantage
        home_advantage = random.uniform(3, 8)
        
        # Recent form (last 5 matches win percentage)
        home_form = random.uniform(0, 1)
        away_form = random.uniform(0, 1)
        
        # Head to head record
        h2h_home_wins = random.randint(0, 10)
        h2h_away_wins = random.randint(0, 10)
        h2h_draws = random.randint(0, 5)
        
        # Player statistics
        home_avg_goals = random.uniform(0.5, 3.0)
        away_avg_goals = random.uniform(0.5, 3.0)
        home_avg_conceded = random.uniform(0.3, 2.5)
        away_avg_conceded = random.uniform(0.3, 2.5)
        
        # Injuries and suspensions
        home_key_players_missing = random.randint(0, 3)
        away_key_players_missing = random.randint(0, 3)
        
        # Weather conditions
        weather_impact = random.uniform(-2, 2)
        
        # Match day factors
        is_weekend = random.choice([0, 1])
        is_derby = 1 if ('Manchester' in home_team and 'Manchester' in away_team) or \
                       ('Liverpool' in home_team and 'Everton' in away_team) or \
                       ('Arsenal' in home_team and 'Tottenham' in away_team) or \
                       ('Chelsea' in home_team and 'Fulham' in away_team) else 0
        
        # Days since last match
        home_rest_days = random.randint(3, 14)
        away_rest_days = random.randint(3, 14)
        
        # League position influence
        home_position = random.randint(1, 20)
        away_position = random.randint(1, 20)
        
        # Calculate match outcome based on all factors
        home_strength = (home_rating + home_advantage + home_form * 10 + 
                        home_avg_goals * 5 - home_avg_conceded * 3 - 
                        home_key_players_missing * 2 + weather_impact +
                        (21 - home_position) * 0.5 + home_rest_days * 0.1)
        
        away_strength = (away_rating + away_form * 10 + away_avg_goals * 5 - 
                        away_avg_conceded * 3 - away_key_players_missing * 2 - 
                        weather_impact + (21 - away_position) * 0.5 + 
                        away_rest_days * 0.1)
        
        # Add some randomness
        home_strength += random.uniform(-5, 5)
        away_strength += random.uniform(-5, 5)
        
        # Determine outcome
        if home_strength > away_strength + 3:
            result = 'Home Win'
        elif away_strength > home_strength + 3:
            result = 'Away Win'
        else:
            result = 'Draw'
        
        # Add some realistic probability adjustments
        prob_adjustment = random.random()
        if prob_adjustment < 0.45:  # 45% home wins
            if result != 'Home Win':
                result = 'Home Win' if random.random() < 0.3 else result
        elif prob_adjustment < 0.75:  # 30% away wins
            if result != 'Away Win':
                result = 'Away Win' if random.random() < 0.2 else result
        # 25% draws
        
        data.append({
            'home_team': home_team,
            'away_team': away_team,
            'home_rating': home_rating,
            'away_rating': away_rating,
            'home_advantage': home_advantage,
            'home_form': home_form,
            'away_form': away_form,
            'h2h_home_wins': h2h_home_wins,
            'h2h_away_wins': h2h_away_wins,
            'h2h_draws': h2h_draws,
            'home_avg_goals': home_avg_goals,
            'away_avg_goals': away_avg_goals,
            'home_avg_conceded': home_avg_conceded,
            'away_avg_conceded': away_avg_conceded,
            'home_key_players_missing': home_key_players_missing,
            'away_key_players_missing': away_key_players_missing,
            'weather_impact': weather_impact,
            'is_weekend': is_weekend,
            'is_derby': is_derby,
            'home_rest_days': home_rest_days,
            'away_rest_days': away_rest_days,
            'home_position': home_position,
            'away_position': away_position,
            'result': result
        })
    
    return pd.DataFrame(data)

# Model creation function
def create_model(input_shape, num_classes):
    """Create a deep learning model for football prediction"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_shape,)),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(32, activation='relu'),
        Dropout(0.2),
        
        Dense(16, activation='relu'),
        Dropout(0.1),
        
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Data preprocessing function
def preprocess_data(df):
    """Preprocess the data for training"""
    # Encode categorical variables
    le_home = LabelEncoder()
    le_away = LabelEncoder()
    le_result = LabelEncoder()
    
    df['home_team_encoded'] = le_home.fit_transform(df['home_team'])
    df['away_team_encoded'] = le_away.fit_transform(df['away_team'])
    df['result_encoded'] = le_result.fit_transform(df['result'])
    
    # Features for training
    feature_columns = [
        'home_team_encoded', 'away_team_encoded', 'home_rating', 'away_rating',
        'home_advantage', 'home_form', 'away_form', 'h2h_home_wins',
        'h2h_away_wins', 'h2h_draws', 'home_avg_goals', 'away_avg_goals',
        'home_avg_conceded', 'away_avg_conceded', 'home_key_players_missing',
        'away_key_players_missing', 'weather_impact', 'is_weekend', 'is_derby',
        'home_rest_days', 'away_rest_days', 'home_position', 'away_position'
    ]
    
    X = df[feature_columns].values
    y = df['result_encoded'].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler, le_home, le_away, le_result

# Calculate team statistics
def calculate_team_stats(df):
    """Calculate comprehensive team statistics"""
    stats = {}
    
    for team in TEAMS:
        home_matches = df[df['home_team'] == team]
        away_matches = df[df['away_team'] == team]
        
        # Home record
        home_wins = len(home_matches[home_matches['result'] == 'Home Win'])
        home_draws = len(home_matches[home_matches['result'] == 'Draw'])
        home_losses = len(home_matches[home_matches['result'] == 'Away Win'])
        
        # Away record
        away_wins = len(away_matches[away_matches['result'] == 'Away Win'])
        away_draws = len(away_matches[away_matches['result'] == 'Draw'])
        away_losses = len(away_matches[away_matches['result'] == 'Home Win'])
        
        # Overall record
        total_matches = len(home_matches) + len(away_matches)
        total_wins = home_wins + away_wins
        total_draws = home_draws + away_draws
        total_losses = home_losses + away_losses
        
        # Win percentage
        win_percentage = (total_wins / total_matches * 100) if total_matches > 0 else 0
        
        # Average goals
        avg_goals_home = home_matches['home_avg_goals'].mean() if len(home_matches) > 0 else 0
        avg_goals_away = away_matches['away_avg_goals'].mean() if len(away_matches) > 0 else 0
        avg_goals = (avg_goals_home + avg_goals_away) / 2
        
        # Average conceded
        avg_conceded_home = home_matches['home_avg_conceded'].mean() if len(home_matches) > 0 else 0
        avg_conceded_away = away_matches['away_avg_conceded'].mean() if len(away_matches) > 0 else 0
        avg_conceded = (avg_conceded_home + avg_conceded_away) / 2
        
        # Form (recent performance)
        recent_form = (home_matches['home_form'].mean() + away_matches['away_form'].mean()) / 2 if total_matches > 0 else 0
        
        stats[team] = {
            'total_matches': total_matches,
            'wins': total_wins,
            'draws': total_draws,
            'losses': total_losses,
            'win_percentage': win_percentage,
            'avg_goals': avg_goals,
            'avg_conceded': avg_conceded,
            'recent_form': recent_form,
            'home_wins': home_wins,
            'away_wins': away_wins
        }
    
    return stats

# Home page
if option == "Home":
    st.markdown("""
    ## Welcome to the Football Winner Prediction System! ⚽
    
    This application uses deep learning to predict football match outcomes based on comprehensive team and match statistics.
    
    ### Features:
    - **Data Generation**: Create realistic football match datasets
    - **Model Training**: Train deep learning models on match data
    - **Model Testing**: Evaluate prediction accuracy
    - **Match Predictions**: Predict outcomes for upcoming matches
    - **Team Statistics**: Analyze team performance metrics
    
    ### How to use:
    1. Generate sample football data or upload your own CSV file
    2. Train a deep learning model using the match data
    3. Test the model to evaluate its performance
    4. Use the trained model to predict match outcomes
    5. Analyze team statistics and performance trends
    
    ### Prediction Factors:
    - Team ratings and current form
    - Head-to-head record
    - Home advantage
    - Player availability
    - Weather conditions
    - Match importance (derby matches)
    - Rest days between matches
    - League position
    
    ### Supported Teams:
    Premier League teams including Manchester City, Arsenal, Liverpool, Chelsea, and more.
    """)
    
    # Display sample data structure
    st.subheader("Sample Data Structure")
    sample_data = generate_football_data(5)
    st.dataframe(sample_data[['home_team', 'away_team', 'home_rating', 'away_rating', 'home_form', 'away_form', 'result']])

# Generate Data page
elif option == "Generate Data":
    st.header("📊 Generate Football Match Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        num_matches = st.slider("Number of matches to generate", 100, 5000, 1000)
    
    with col2:
        if st.button("Generate Data", type="primary"):
            with st.spinner("Generating football data..."):
                data = generate_football_data(num_matches)
                st.session_state.data = data
                st.success(f"Generated {num_matches} matches successfully!")
    
    if 'data' in st.session_state:
        st.subheader("Generated Data Preview")
        st.dataframe(st.session_state.data.head())
        
        # Data statistics
        st.subheader("Data Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Matches", len(st.session_state.data))
        
        with col2:
            st.metric("Features", len(st.session_state.data.columns) - 1)
        
        with col3:
            home_wins = len(st.session_state.data[st.session_state.data['result'] == 'Home Win'])
            st.metric("Home Wins", f"{home_wins} ({home_wins/len(st.session_state.data)*100:.1f}%)")
        
        with col4:
            away_wins = len(st.session_state.data[st.session_state.data['result'] == 'Away Win'])
            st.metric("Away Wins", f"{away_wins} ({away_wins/len(st.session_state.data)*100:.1f}%)")
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Result distribution
            result_counts = st.session_state.data['result'].value_counts()
            fig_result = px.pie(
                values=result_counts.values,
                names=result_counts.index,
                title="Match Result Distribution",
                color_discrete_map={
                    'Home Win': '#4CAF50',
                    'Away Win': '#F44336',
                    'Draw': '#FF9800'
                }
            )
            st.plotly_chart(fig_result, use_container_width=True)
        
        with col2:
            # Team appearance frequency
            home_counts = st.session_state.data['home_team'].value_counts()
            away_counts = st.session_state.data['away_team'].value_counts()
            total_counts = home_counts + away_counts
            
            fig_teams = px.bar(
                x=total_counts.head(10).values,
                y=total_counts.head(10).index,
                orientation='h',
                title="Top 10 Teams by Match Frequency"
            )
            st.plotly_chart(fig_teams, use_container_width=True)
        
        # Rating distribution
        st.subheader("Team Rating Distribution")
        fig_rating = px.histogram(
            st.session_state.data,
            x='home_rating',
            nbins=20,
            title="Distribution of Team Ratings"
        )
        st.plotly_chart(fig_rating, use_container_width=True)
        
        # Download data
        csv = st.session_state.data.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="football_match_data.csv",
            mime="text/csv"
        )

# Train Model page
elif option == "Train Model":
    st.header("🧠 Train Deep Learning Model")
    
    # Check if data exists
    if 'data' not in st.session_state:
        st.warning("Please generate data first or upload a CSV file.")
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file is not None:
            st.session_state.data = pd.read_csv(uploaded_file)
            st.success("Data uploaded successfully!")
    
    if 'data' in st.session_state:
        st.subheader("Training Configuration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        
        with col2:
            epochs = st.slider("Epochs", 10, 100, 50)
        
        with col3:
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=2)
        
        if st.button("Train Model", type="primary"):
            with st.spinner("Training model..."):
                # Preprocess data
                X, y, scaler, le_home, le_away, le_result = preprocess_data(st.session_state.data)
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                
                # Create model
                model = create_model(X.shape[1], len(np.unique(y)))
                
                # Train model
                history = model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.2,
                    verbose=0
                )
                
                # Save model
                model.save('football_prediction_model.h5')
                
                # Store in session state
                st.session_state.model = model
                st.session_state.scaler = scaler
                st.session_state.le_home = le_home
                st.session_state.le_away = le_away
                st.session_state.le_result = le_result
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.history = history
                
                st.success("Model trained successfully!")
                
                # Display training results
                st.subheader("Training Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Training history
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(
                        y=history.history['loss'],
                        name='Training Loss',
                        line=dict(color='red')
                    ))
                    fig_loss.add_trace(go.Scatter(
                        y=history.history['val_loss'],
                        name='Validation Loss',
                        line=dict(color='blue')
                    ))
                    fig_loss.update_layout(title='Model Loss', xaxis_title='Epoch', yaxis_title='Loss')
                    st.plotly_chart(fig_loss, use_container_width=True)
                
                with col2:
                    # Accuracy history
                    fig_acc = go.Figure()
                    fig_acc.add_trace(go.Scatter(
                        y=history.history['accuracy'],
                        name='Training Accuracy',
                        line=dict(color='green')
                    ))
                    fig_acc.add_trace(go.Scatter(
                        y=history.history['val_accuracy'],
                        name='Validation Accuracy',
                        line=dict(color='orange')
                    ))
                    fig_acc.update_layout(title='Model Accuracy', xaxis_title='Epoch', yaxis_title='Accuracy')
                    st.plotly_chart(fig_acc, use_container_width=True)
                
                # Final metrics
                final_train_acc = history.history['accuracy'][-1]
                final_val_acc = history.history['val_accuracy'][-1]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Final Training Accuracy", f"{final_train_acc:.4f}")
                with col2:
                    st.metric("Final Validation Accuracy", f"{final_val_acc:.4f}")

# Test Model page
elif option == "Test Model":
    st.header("🔍 Test Model Performance")
    
    if 'model' not in st.session_state:
        st.warning("Please train a model first.")
        
        # Option to load existing model
        if st.button("Load Existing Model"):
            try:
                model = load_model('football_prediction_model.h5')
                st.session_state.model = model
                st.success("Model loaded successfully!")
            except:
                st.error("No saved model found. Please train a model first.")
    
    if 'model' in st.session_state and 'X_test' in st.session_state:
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        le_result = st.session_state.le_result
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred_classes)
        
        st.subheader("Model Performance")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Test Accuracy", f"{accuracy:.4f}")
        
        with col2:
            st.metric("Test Samples", len(y_test))
        
        with col3:
            st.metric("Classes", len(le_result.classes_))
        
        # Classification report
        st.subheader("Classification Report")
        report = classification_report(
            y_test, y_pred_classes,
            target_names=le_result.classes_,
            output_dict=True
        )
        
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df)
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred_classes)
        
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual"),
            x=le_result.classes_,
            y=le_result.classes_,
            text_auto=True,
            title="Confusion Matrix",
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Prediction confidence distribution
        st.subheader("Prediction Confidence Distribution")
        max_probs = np.max(y_pred, axis=1)
        
        fig_conf = px.histogram(
            x=max_probs,
            nbins=50,
            title="Distribution of Prediction Confidence",
            labels=dict(x="Confidence", y="Count")
        )
        st.plotly_chart(fig_conf, use_container_width=True)
        
        # Result-wise accuracy
        st.subheader("Result-wise Accuracy")
        result_accuracy = {}
        for i, result in enumerate(le_result.classes_):
            mask = y_test == i
            if np.sum(mask) > 0:
                result_accuracy[result] = accuracy_score(y_test[mask], y_pred_classes[mask])
        
        col1, col2, col3 = st.columns(3)
        for i, (result, acc) in enumerate(result_accuracy.items()):
            with [col1, col2, col3][i]:
                st.metric(f"{result} Accuracy", f"{acc:.3f}")

# Make Predictions page
elif option == "Make Predictions":
    st.header("🔮 Predict Match Outcome")
    
    if 'model' not in st.session_state:
        st.warning("Please train a model first or load an existing one.")
        
        if st.button("Load Existing Model"):
            try:
                model = load_model('football_prediction_model.h5')
                st.session_state.model = model
                st.success("Model loaded successfully!")
            except:
                st.error("No saved model found. Please train a model first.")
    
    if 'model' in st.session_state and 'scaler' in st.session_state:
        st.subheader("Enter Match Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Home Team")
            home_team = st.selectbox("Home Team", TEAMS, key="home")
            home_rating = st.slider("Home Team Rating", 30, 100, 70)
            home_form = st.slider("Home Team Form", 0.0, 1.0, 0.5, 0.1)
            home_avg_goals = st.slider("Home Avg Goals", 0.0, 4.0, 1.5, 0.1)
            home_avg_conceded = st.slider("Home Avg Conceded", 0.0, 3.0, 1.0, 0.1)
            home_key_players_missing = st.slider("Home Key Players Missing", 0, 5, 0)
            home_rest_days = st.slider("Home Rest Days", 1, 14, 7)
            home_position = st.slider("Home League Position", 1, 20, 10)
        
        with col2:
            st.markdown("### Away Team")
            away_team = st.selectbox("Away Team", [t for t in TEAMS if t != home_team], key="away")
            away_rating = st.slider("Away Team Rating", 30, 100, 70)
            away_form = st.slider("Away Team Form", 0.0, 1.0, 0.5, 0.1)
            away_avg_goals = st.slider("Away Avg Goals", 0.0, 4.0, 1.5, 0.1)
            away_avg_conceded = st.slider("Away Avg Conceded", 0.0, 3.0, 1.0, 0.1)
            away_key_players_missing = st.slider("Away Key Players Missing", 0, 5, 0)
            away_rest_days = st.slider("Away Rest Days", 1, 14, 7)
            away_position = st.slider("Away League Position", 1, 20, 10)
        
        st.subheader("Match Conditions")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            home_advantage = st.slider("Home Advantage", 0.0, 10.0, 5.0, 0.5)
            weather_impact = st.slider("Weather Impact", -3.0, 3.0, 0.0, 0.5)
        
        with col2:
            is_weekend = st.selectbox("Weekend Match", [0, 1], index=1)
            is_derby = st.selectbox("Derby Match", [0, 1], index=0)
        
        with col3:
            h2h_home_wins = st.slider("H2H Home Wins", 0, 10, 3)
            h2h_away_wins = st.slider("H2H Away Wins", 0, 10, 3)
            h2h_draws = st.slider("H2H Draws", 0, 5, 2)
        
        if st.button("Predict Match Outcome", type="primary"):
            # Prepare input data
            le_home = st.session_state.le_home
            le_away = st.session_state.le_away
            
            try:
                home_encoded = le_home.transform([home_team])[0]
                away_encoded = le_away.transform([away_team])[0]
            except:
                st.error("Team not found in training data. Please retrain the model with updated data.")
                st.stop()
            
            input_data = np.array([[
                home_encoded, away_encoded, home_rating, away_rating,
                home_advantage, home_form, away_form, h2h_home_wins,
                h2h_away_wins, h2h_draws, home_avg_goals, away_avg_goals,
                home_avg_conceded, away_avg_conceded, home_key_players_missing,
                away_key_players_missing, weather_impact, is_weekend, is_derby,
                home_rest_days, away_rest_days, home_position, away_position
            ]])
            
            # Scale input data
            scaler = st.session_state.scaler
            input_scaled = scaler.transform(input_data)
            
            # Make prediction
            model = st.session_state.model
            prediction = model.predict(input_scaled)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Get result name
            le_result = st.session_state.le_result
            result_name = le_result.inverse_transform([predicted_class])[0]
            
            # Display result
            if result_name == 'Home Win':
                winner = home_team
                color = "#4CAF50"
            elif result_name == 'Away Win':
                winner = away_team
                color = "#F44336"
            else:
                winner = "Draw"
                color = "#FF9800"
            
            st.markdown(f"""
            <div class="prediction-result" style="background: {color};">
                <h2>Match Prediction</h2>
                <h3>{home_team} vs {away_team}</h3>
                <h2>Result: {result_name}</h2>
                <p>Confidence: {confidence:.2%}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show all probabilities
            st.subheader("Outcome Probabilities")
            
            prob_df = pd.DataFrame({
                'Outcome': le_result.classes_,
                'Probability': prediction[0]
            }).sort_values('Probability', ascending=False)
            
            # Color mapping for outcomes
            color_map = {
                'Home Win': '#4CAF50',
                'Away Win': '#F44336',
                'Draw': '#FF9800'
            }
            
            fig_prob = px.bar(
                prob_df,
                x='Outcome',
                y='Probability',
                title="Match Outcome Probabilities",
                color='Outcome',
                color_discrete_map=color_map
            )
            fig_prob.update_layout(showlegend=False)
            st.plotly_chart(fig_prob, use_container_width=True)
            
            # Detailed analysis
            st.subheader("Match Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="team-stats">
                    <h4>{home_team} (Home)</h4>
                    <p>Rating: {home_rating}/100</p>
                    <p>Form: {home_form:.1%}</p>
                    <p>Avg Goals: {home_avg_goals:.1f}</p>
                    <p>Avg Conceded: {home_avg_conceded:.1f}</p>
                    <p>Position: {home_position}</p>
                    <p>Missing Players: {home_key_players_missing}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="team-stats">
                    <h4>{away_team} (Away)</h4>
                    <p>Rating: {away_rating}/100</p>
                    <p>Form: {away_form:.1%}</p>
                    <p>Avg Goals: {away_avg_goals:.1f}</p>
                    <p>Avg Conceded: {away_avg_conceded:.1f}</p>
                    <p>Position: {away_position}</p>
                    <p>Missing Players: {away_key_players_missing}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Key factors
            st.subheader("Key Factors")
            
            factors = []
            if home_advantage > 6:
                factors.append("Strong home advantage")
            if abs(home_rating - away_rating) > 15:
                factors.append("Significant rating difference")
            if abs(home_form - away_form) > 0.3:
                factors.append("Form difference")
            if home_key_players_missing > 2 or away_key_players_missing > 2:
                factors.append("Key player absences")
            if is_derby:
                factors.append("Derby match - unpredictable")
            if weather_impact > 1 or weather_impact < -1:
                factors.append("Weather impact")
            
            if factors:
                for factor in factors:
                    st.write(f"• {factor}")
            else:
                st.write("• Well-balanced match")
            
            # Betting odds simulation
            st.subheader("Simulated Betting Odds")
            
            home_odds = 1 / prediction[0][le_result.transform(['Home Win'])[0]]
            away_odds = 1 / prediction[0][le_result.transform(['Away Win'])[0]]
            draw_odds = 1 / prediction[0][le_result.transform(['Draw'])[0]]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(f"{home_team} Win", f"{home_odds:.2f}")
            
            with col2:
                st.metric("Draw", f"{draw_odds:.2f}")
            
            with col3:
                st.metric(f"{away_team} Win", f"{away_odds:.2f}")

# Team Statistics page
elif option == "Team Statistics":
    st.header("📈 Team Statistics Analysis")
    
    if 'data' not in st.session_state:
        st.warning("Please generate data first.")
    else:
        # Calculate team statistics
        team_stats = calculate_team_stats(st.session_state.data)
        
        # Convert to DataFrame for easier handling
        stats_df = pd.DataFrame(team_stats).T
        stats_df = stats_df.sort_values('win_percentage', ascending=False)
        
        # Team selector
        selected_team = st.selectbox("Select Team for Detailed Analysis", TEAMS)
        
        if selected_team in team_stats:
            team_data = team_stats[selected_team]
            
            # Team overview
            st.subheader(f"{selected_team} Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Matches", team_data['total_matches'])
            
            with col2:
                st.metric("Win Rate", f"{team_data['win_percentage']:.1f}%")
            
            with col3:
                st.metric("Avg Goals", f"{team_data['avg_goals']:.2f}")
            
            with col4:
                st.metric("Avg Conceded", f"{team_data['avg_conceded']:.2f}")
            
            # Detailed statistics
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Record Breakdown")
                record_data = pd.DataFrame({
                    'Result': ['Wins', 'Draws', 'Losses'],
                    'Count': [team_data['wins'], team_data['draws'], team_data['losses']]
                })
                
                fig_record = px.pie(
                    record_data,
                    values='Count',
                    names='Result',
                    title=f"{selected_team} Record",
                    color_discrete_map={
                        'Wins': '#4CAF50',
                        'Draws': '#FF9800',
                        'Losses': '#F44336'
                    }
                )
                st.plotly_chart(fig_record, use_container_width=True)
            
            with col2:
                st.subheader("Home vs Away Performance")
                performance_data = pd.DataFrame({
                    'Venue': ['Home', 'Away'],
                    'Wins': [team_data['home_wins'], team_data['away_wins']]
                })
                
                fig_venue = px.bar(
                    performance_data,
                    x='Venue',
                    y='Wins',
                    title=f"{selected_team} Home vs Away Wins",
                    color='Venue',
                    color_discrete_map={'Home': '#4CAF50', 'Away': '#2196F3'}
                )
                st.plotly_chart(fig_venue, use_container_width=True)
        
        # League table
        st.subheader("League Table (Based on Win Percentage)")
        
        # Create league table
        league_table = stats_df[['total_matches', 'wins', 'draws', 'losses', 'win_percentage', 'avg_goals', 'avg_conceded']].copy()
        league_table['points'] = league_table['wins'] * 3 + league_table['draws']
        league_table['goal_difference'] = league_table['avg_goals'] - league_table['avg_conceded']
        league_table = league_table.sort_values(['points', 'goal_difference'], ascending=[False, False])
        
        # Reset index to get position
        league_table.reset_index(inplace=True)
        league_table.index += 1
        
        # Format for display
        display_table = league_table.copy()
        display_table.columns = ['Team', 'Matches', 'Wins', 'Draws', 'Losses', 'Win %', 'Avg Goals', 'Avg Conceded', 'Points', 'Goal Diff']
        display_table['Win %'] = display_table['Win %'].round(1)
        display_table['Avg Goals'] = display_table['Avg Goals'].round(2)
        display_table['Avg Conceded'] = display_table['Avg Conceded'].round(2)
        display_table['Goal Diff'] = display_table['Goal Diff'].round(2)
        
        st.dataframe(display_table, use_container_width=True)
        
        # Top performers
        st.subheader("Top Performers")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Highest Win Rate**")
            top_win_rate = stats_df.nlargest(5, 'win_percentage')[['win_percentage']]
            for team, row in top_win_rate.iterrows():
                st.write(f"• {team}: {row['win_percentage']:.1f}%")
        
        with col2:
            st.markdown("**Best Attack**")
            top_attack = stats_df.nlargest(5, 'avg_goals')[['avg_goals']]
            for team, row in top_attack.iterrows():
                st.write(f"• {team}: {row['avg_goals']:.2f} goals")
        
        with col3:
            st.markdown("**Best Defense**")
            top_defense = stats_df.nsmallest(5, 'avg_conceded')[['avg_conceded']]
            for team, row in top_defense.iterrows():
                st.write(f"• {team}: {row['avg_conceded']:.2f} conceded")
        
        # Win percentage distribution
        st.subheader("Win Percentage Distribution")
        
        fig_dist = px.histogram(
            stats_df,
            x='win_percentage',
            nbins=15,
            title="Distribution of Team Win Percentages",
            labels={'win_percentage': 'Win Percentage (%)', 'count': 'Number of Teams'}
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Correlation analysis
        st.subheader("Performance Correlations")
        
        correlation_data = stats_df[['win_percentage', 'avg_goals', 'avg_conceded', 'recent_form']].corr()
        
        fig_corr = px.imshow(
            correlation_data,
            labels=dict(x="Metrics", y="Metrics", color="Correlation"),
            x=correlation_data.columns,
            y=correlation_data.columns,
            color_continuous_scale='RdBu',
            title="Performance Metrics Correlation"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("Made with ⚽ using Streamlit and TensorFlow | Football Prediction System")
st.markdown("*Predictions are based on historical data and statistical models. Actual results may vary.*")