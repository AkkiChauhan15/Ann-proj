# CA-2 Project Exhibition: ML Web Application
# Author: Abhijeet Singh

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder

# --- Page Configuration ---
st.set_page_config(page_title="Play Store ML Dashboard", page_icon="📊", layout="wide")

# --- Custom CSS for visual appeal ---
st.markdown("""
    <style>
    .main-header { font-size: 40px; font-weight: bold; color: #1E88E5; margin-bottom: 0px; }
    .sub-header { font-size: 20px; color: #424242; margin-bottom: 20px; }
    /* Improved Metric Card Styling */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar Navigation ---
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/Google_Play_Store_logo_%282022%29.svg/512px-Google_Play_Store_logo_%282022%29.svg.png", width=150)
st.sidebar.title("ML Pipeline Steps")
menu = st.sidebar.radio("Navigate", [
    "1. Input Data", 
    "2. Exploratory Data Analysis", 
    "3. Data Engineering & Cleaning", 
    "4. Feature Selection", 
    "5. Data Split", 
    "6. Model Selection", 
    "7. Training & K-Fold", 
    "8. Performance Metrics"
])

# --- Helper Function to Load Data ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("googleplaystore.csv")
        return df
    except FileNotFoundError:
        return None

if 'df' not in st.session_state:
    st.session_state.df = load_data()

st.markdown('<p class="main-header">🚀 Google Play Store ML Pipeline</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Interactive Machine Learning Dashboard</p>', unsafe_allow_html=True)
st.divider()

if st.session_state.df is None:
    st.error("⚠️ 'googleplaystore.csv' not found! Please place it in the same folder as this script.")
    st.stop()

df = st.session_state.df

# ==========================================
# STEP 1: INPUT DATA
# ==========================================
if menu == "1. Input Data":
    st.header("📂 1. Input Data")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Missing Values", df.isna().sum().sum())
    
    st.write("### Raw Dataset Preview")
    # Added bordered container to make the box clearly visible
    with st.container(border=True):
        st.dataframe(df.head(15), use_container_width=True)

# ==========================================
# STEP 2: EDA
# ==========================================
elif menu == "2. Exploratory Data Analysis":
    st.header("🔍 2. Exploratory Data Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("App Categories Distribution")
            category_counts = df['Category'].value_counts().reset_index()
            category_counts.columns = ['Category', 'Count']
            fig = px.bar(category_counts.head(10), x='Category', y='Count', color='Count', color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        with st.container(border=True):
            st.subheader("Content Rating Breakdown")
            content_counts = df['Content Rating'].value_counts().reset_index()
            content_counts.columns = ['Content Rating', 'Count']
            fig = px.pie(content_counts, values='Count', names='Content Rating', hole=0.4)
            st.plotly_chart(fig, use_container_width=True)

# ==========================================
# STEP 3: DATA ENGINEERING & CLEANING
# ==========================================
elif menu == "3. Data Engineering & Cleaning":
    st.header("🛠️ 3. Data Engineering & Cleaning")
    st.write("The Google Play Store dataset contains strings in numeric columns. We must clean this for our ML models.")
    
    if st.button("✨ Auto-Clean Dataset", type="primary"):
        df_clean = df.copy()
        df_clean['Reviews'] = pd.to_numeric(df_clean['Reviews'], errors='coerce')
        df_clean['Installs'] = df_clean['Installs'].str.replace('+', '', regex=False).str.replace(',', '', regex=False)
        df_clean['Installs'] = pd.to_numeric(df_clean['Installs'], errors='coerce')
        df_clean['Price'] = df_clean['Price'].str.replace('$', '', regex=False)
        df_clean['Price'] = pd.to_numeric(df_clean['Price'], errors='coerce')
        df_clean.dropna(subset=['Installs', 'Price'], inplace=True)
        df_clean['Rating'] = df_clean['Rating'].fillna(df_clean['Rating'].mean())
        
        st.session_state.df_clean = df_clean
        st.success("Data Cleaned Successfully!")
        
        with st.container(border=True):
            st.dataframe(df_clean[['App', 'Rating', 'Reviews', 'Installs', 'Price']].head(), use_container_width=True)

# ==========================================
# STEP 4: FEATURE SELECTION
# ==========================================
elif menu == "4. Feature Selection":
    st.header("🎯 4. Feature Selection")
    if 'df_clean' not in st.session_state:
        st.warning("Please run the Cleaning step first!")
    else:
        df_clean = st.session_state.df_clean
        num_cols = df_clean.select_dtypes(include=np.number).columns.tolist()
        
        with st.container(border=True):
            st.subheader("Correlation Heatmap")
            corr = df_clean[num_cols].corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
            st.plotly_chart(fig, use_container_width=True)
        
        with st.container(border=True):
            target = st.selectbox("Select Target Variable for ML:", num_cols, index=num_cols.index('Rating') if 'Rating' in num_cols else 0)
            features = st.multiselect("Select Features to Train On:", num_cols, default=[c for c in num_cols if c != target])
            st.session_state.target = target
            st.session_state.features = features

# ==========================================
# STEP 5: DATA SPLIT
# ==========================================
elif menu == "5. Data Split":
    st.header("✂️ 5. Data Split")
    if 'features' not in st.session_state or not st.session_state.features:
        st.warning("Please select features in the Feature Selection step.")
    else:
        with st.container(border=True):
            test_size = st.slider("Test Size Percentage", 10, 50, 20)
            
            col1, col2 = st.columns(2)
            train_qty = 100 - test_size
            col1.metric("Training Set Size", f"{train_qty}%")
            col2.metric("Testing Set Size", f"{test_size}%")
            
            if st.button("Confirm Split"):
                X = st.session_state.df_clean[st.session_state.features]
                y = st.session_state.df_clean[st.session_state.target]
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)
                
                st.session_state.split_data = (X_train, X_test, y_train, y_test)
                st.success("Dataset successfully split into Training and Testing sets!")

# ==========================================
# STEP 6: MODEL SELECTION
# ==========================================
elif menu == "6. Model Selection":
    st.header("⚙️ 6. Model Selection")
    with st.container(border=True):
        problem_type = st.radio("Problem Type:", ["Regression (Predicting a Number)", "Classification (Predicting a Category)"])
        st.session_state.prob_type = problem_type
        
        if "Regression" in problem_type:
            model_name = st.selectbox("Choose Algorithm:", ["Random Forest Regressor", "Linear Regression"])
        else:
            model_name = st.selectbox("Choose Algorithm:", ["Random Forest Classifier", "Logistic Regression"])
            
        st.session_state.model_name = model_name
        st.info(f"Model **{model_name}** selected.")

# ==========================================
# STEP 7: TRAINING & K-FOLD
# ==========================================
elif menu == "7. Training & K-Fold":
    st.header("🧠 7. Model Training & K-Fold Validation")
    if 'split_data' not in st.session_state or 'model_name' not in st.session_state:
        st.warning("Please complete Split and Model Selection steps first.")
    else:
        with st.container(border=True):
            k_folds = st.number_input("Number of K-Folds", min_value=2, max_value=10, value=5)
            
            if st.button("Initialize Training Sequence", type="primary"):
                X_train, X_test, y_train, y_test = st.session_state.split_data
                model_name = st.session_state.model_name
                
                if model_name == "Random Forest Regressor": model = RandomForestRegressor()
                elif model_name == "Linear Regression": model = LinearRegression()
                elif model_name == "Random Forest Classifier": model = RandomForestClassifier()
                elif model_name == "Logistic Regression": model = LogisticRegression(max_iter=1000)
                
                with st.spinner("Executing K-Fold Cross Validation..."):
                    cv_scores = cross_val_score(model, X_train, y_train, cv=k_folds)
                
                with st.spinner("Fitting Final Model..."):
                    model.fit(X_train, y_train)
                    
                st.session_state.model = model
                st.session_state.cv_scores = cv_scores
                st.success("Training Complete!")
                
                fig = px.line(x=range(1, k_folds+1), y=cv_scores, markers=True, title="Cross Validation Scores across Folds", labels={'x':'Fold', 'y':'Score'})
                st.plotly_chart(fig, use_container_width=True)

# ==========================================
# STEP 8: PERFORMANCE METRICS
# ==========================================
elif menu == "8. Performance Metrics":
    st.header("📈 8. Performance Metrics")
    if 'model' not in st.session_state:
        st.warning("Model has not been trained yet.")
    else:
        X_train, X_test, y_train, y_test = st.session_state.split_data
        model = st.session_state.model
        y_pred = model.predict(X_test)
        
        with st.container(border=True):
            col1, col2, col3 = st.columns(3)
            if "Regression" in st.session_state.prob_type:
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                col1.metric("Mean Squared Error (MSE)", f"{mse:.4f}")
                col2.metric("R² Score", f"{r2:.4f}")
                
                st.subheader("Actual vs Predicted")
                fig = px.scatter(x=y_test, y=y_pred, labels={'x':'Actual Values', 'y':'Predicted Values'}, opacity=0.6)
                fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(), x1=y_test.max(), y1=y_test.max(), line=dict(color="red", dash="dash"))
                st.plotly_chart(fig, use_container_width=True)
            else:
                acc = accuracy_score(y_test, y_pred)
                col1.metric("Model Accuracy", f"{acc*100:.2f}%")