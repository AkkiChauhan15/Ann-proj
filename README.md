# 🚀 Google Play Store ML Pipeline Dashboard

This project is an interactive Machine Learning web application built using Streamlit, Python, and Scikit-Learn. It was designed for the CA-2 Project Exhibition (Machine Learning & ANN) to demonstrate a complete, end-to-end ML pipeline.
here is the link to access : https://appplaystore-ml-pipeline-dashboard-pox9hy2lkl2t5nldf4p8jb.streamlit.app/

## 📋 Overview
The application allows users to upload the Google Play Store dataset, clean it, perform exploratory data analysis, select features, train machine learning models (Regression or Classification), and evaluate their performance—all through a visually appealing, interactive web interface.

## ✨ Features
1. **Input Data:** View raw data, shape, and missing values.
2. **Exploratory Data Analysis (EDA):** Visual distributions of App Categories and Content Ratings using Plotly.
3. **Data Engineering & Cleaning:** Automated cleaning of string-based numeric columns (`Installs`, `Price`, `Reviews`) and handling missing values.
4. **Feature Selection:** Correlation heatmaps to identify the best predictors for your target variable.
5. **Data Split:** Interactive slider to split data into training and testing sets.
6. **Model Selection:** Choose between algorithms like Random Forest, Linear/Logistic Regression.
7. **Model Training & K-Fold Validation:** Train the model and visualize Cross-Validation scores.
8. **Performance Metrics:** View R² Score, Mean Squared Error (MSE), or Accuracy, complete with Actual vs. Predicted scatter plots.

## 🛠️ Prerequisites
Ensure you have Python installed. The required libraries are listed in `requirements.txt`:
- streamlit
- pandas
- numpy
- scikit-learn
- plotly
- matplotlib
- seaborn

## 🚀 How to Run Locally
1. Clone or download this repository.
2. Ensure the `googleplaystore.csv` file is in the root directory.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
