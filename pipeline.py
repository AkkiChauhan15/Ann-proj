import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import DBSCAN, OPTICS, KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report

st.set_page_config(page_title="Play Store ML Pipeline", layout="wide")
st.title("🚀 Professional ML Pipeline Dashboard")

# Horizontal Expansion using Tabs
tabs = st.tabs([
    "1. Data Input", "2. EDA", "3. Cleaning & Engineering", 
    "4. Feature Selection", "5. Split", "6. Model Selection", 
    "7. Training", "8. Metrics & Tuning"
])

# Initialize session state for data persistence across tabs
if 'df' not in st.session_state:
    st.session_state.df = None
if 'target' not in st.session_state:
    st.session_state.target = None

# --- TAB 1: Data Input ---
with tabs[0]:
    st.header("Data Input & Setup")
    problem_type = st.radio("Select Problem Type:", ["Classification", "Regression"])
    st.session_state.problem_type = problem_type
    
    uploaded_file = st.file_uploader("Upload Google Play Store CSV", type="csv")
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success("Data uploaded successfully!")
        st.dataframe(df.head())
        
        target_col = st.selectbox("Select Target Feature:", df.columns)
        st.session_state.target = target_col

        if st.checkbox("Show PCA Shape (Numeric Data Only)"):
            num_df = df.select_dtypes(include=np.number).dropna()
            if num_df.shape[1] > 1:
                pca = PCA(n_components=2)
                components = pca.fit_transform(StandardScaler().fit_transform(num_df))
                fig = px.scatter(x=components[:, 0], y=components[:, 1], title="2D PCA of Numeric Features")
                st.plotly_chart(fig)
            else:
                st.warning("Not enough numeric features for PCA.")

# --- TAB 2: EDA ---
with tabs[1]:
    st.header("Exploratory Data Analysis")
    if st.session_state.df is not None:
        df = st.session_state.df
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Dataset Info**")
            st.write(df.describe(include='all'))
        with col2:
            st.write("**Missing Values**")
            st.write(df.isnull().sum())
            
        st.write("**Target Distribution**")
        if st.session_state.problem_type == "Classification":
            fig = px.histogram(df, x=st.session_state.target)
        else:
            fig = px.box(df, y=st.session_state.target)
        st.plotly_chart(fig)

# --- TAB 3: Data Engineering & Cleaning ---
with tabs[2]:
    st.header("Data Engineering & Cleaning")
    if st.session_state.df is not None:
        df = st.session_state.df.copy()
        
        st.subheader("Play Store Specific Cleaning")
        if st.button("Clean 'Installs', 'Price', and 'Size' columns"):
            # Remove + and , from Installs
            if 'Installs' in df.columns:
                df['Installs'] = df['Installs'].str.replace('+', '').str.replace(',', '').replace('Free', '0').astype(float)
            # Remove $ from Price
            if 'Price' in df.columns:
                df['Price'] = df['Price'].str.replace('$', '').replace('Everyone', '0').astype(float)
            st.session_state.df = df
            st.success("Play Store data cleaned! (Strings converted to floats)")
            st.dataframe(df.head())

        st.subheader("Handle Missing Values")
        num_imputer = st.selectbox("Numeric Imputation Strategy", ["mean", "median", "most_frequent"])
        if st.button("Apply Imputation"):
            num_cols = df.select_dtypes(include=np.number).columns
            imputer = SimpleImputer(strategy=num_imputer)
            df[num_cols] = imputer.fit_transform(df[num_cols])
            st.session_state.df = df
            st.success("Imputation Applied!")

        st.subheader("Outlier Detection")
        outlier_method = st.selectbox("Method", ["None", "Isolation Forest", "DBSCAN"])
        if outlier_method == "Isolation Forest":
            num_cols = df.select_dtypes(include=np.number).dropna().columns
            iso = IsolationForest(contamination=0.05)
            outliers = iso.fit_predict(df[num_cols])
            df['Outlier'] = outliers
            st.write(f"Detected {len(df[df['Outlier'] == -1])} outliers.")
            if st.button("Remove Outliers"):
                df = df[df['Outlier'] == 1].drop('Outlier', axis=1)
                st.session_state.df = df
                st.success("Outliers Removed!")

# --- TAB 4: Feature Selection ---
with tabs[3]:
    st.header("Feature Selection")
    if st.session_state.df is not None:
        st.write("Calculate correlation with target (Numeric features only)")
        df = st.session_state.df
        num_df = df.select_dtypes(include=np.number)
        if st.session_state.target in num_df.columns:
            corr = num_df.corr()[[st.session_state.target]].sort_values(by=st.session_state.target, ascending=False)
            fig = px.bar(corr, x=corr.index, y=st.session_state.target, title="Correlation with Target")
            st.plotly_chart(fig)
            
            features_to_keep = st.multiselect("Select Features to keep:", num_df.columns, default=list(num_df.columns))
            if st.button("Confirm Features"):
                st.session_state.selected_features = features_to_keep
                st.success("Features locked in.")
        else:
            st.warning("Target must be numeric for correlation, or apply Label Encoding first.")

# --- TAB 5: Split ---
with tabs[4]:
    st.header("Data Split")
    if st.session_state.df is not None and 'selected_features' in st.session_state:
        test_size = st.slider("Test Size (%)", 10, 50, 20) / 100
        if st.button("Split Data"):
            X = st.session_state.df[st.session_state.selected_features].drop(columns=[st.session_state.target], errors='ignore')
            y = st.session_state.df[st.session_state.target]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            st.session_state.split_data = (X_train, X_test, y_train, y_test)
            st.success(f"Data split successfully! Training set: {X_train.shape}, Test set: {X_test.shape}")

# --- TAB 6 & 7: Model Selection & Training ---
with tabs[5]:
    st.header("Model Selection")
    model_choice = st.selectbox("Select Algorithm", ["Linear/Logistic Regression", "Random Forest", "SVM"])
    k_folds = st.number_input("K-Fold Validation splits", min_value=2, max_value=10, value=5)

with tabs[6]:
    st.header("Model Training")
    if st.button("Train Model") and 'split_data' in st.session_state:
        X_train, X_test, y_train, y_test = st.session_state.split_data
        
        is_classification = st.session_state.problem_type == "Classification"
        
        if model_choice == "Random Forest":
            model = RandomForestClassifier() if is_classification else RandomForestRegressor()
        elif model_choice == "Linear/Logistic Regression":
            model = LogisticRegression(max_iter=1000) if is_classification else LinearRegression()
        elif model_choice == "SVM":
            model = SVC() if is_classification else SVR()

        with st.spinner('Training and Cross-Validating...'):
            scores = cross_val_score(model, X_train, y_train, cv=k_folds)
            model.fit(X_train, y_train)
            st.session_state.model = model
            st.session_state.cv_scores = scores
        st.success("Training Complete!")
        st.write(f"**Cross-Validation Scores:** {scores}")
        st.write(f"**Mean CV Score:** {scores.mean():.4f}")

# --- TAB 8: Metrics & Tuning ---
with tabs[7]:
    st.header("Performance Metrics & Tuning")
    if 'model' in st.session_state:
        X_train, X_test, y_train, y_test = st.session_state.split_data
        model = st.session_state.model
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        col1, col2 = st.columns(2)
        if st.session_state.problem_type == "Classification":
            with col1:
                st.subheader("Training Metrics")
                st.write(f"Accuracy: {accuracy_score(y_train, y_pred_train):.4f}")
            with col2:
                st.subheader("Testing Metrics")
                st.write(f"Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
                
            if accuracy_score(y_train, y_pred_train) > accuracy_score(y_test, y_pred_test) + 0.15:
                st.warning("⚠️ High chance of OVERFITTING. Training accuracy is significantly higher than testing accuracy.")
        else:
            with col1:
                st.subheader("Training Metrics")
                st.write(f"R2 Score: {r2_score(y_train, y_pred_train):.4f}")
                st.write(f"MSE: {mean_squared_error(y_train, y_pred_train):.4f}")
            with col2:
                st.subheader("Testing Metrics")
                st.write(f"R2 Score: {r2_score(y_test, y_pred_test):.4f}")
                st.write(f"MSE: {mean_squared_error(y_test, y_pred_test):.4f}")