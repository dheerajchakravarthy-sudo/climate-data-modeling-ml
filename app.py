import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set(style="whitegrid")


st.title(" Temperature Anomaly Prediction App")
st.markdown("Upload your dataset and select a model to see analysis and results.")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:
    # Load data
    data = pd.read_csv(uploaded_file)
    st.write("### Data Preview", data.head())

    # Preprocessing
    data.dropna(inplace=True)
    data['Date'] = pd.to_datetime(data['Date'])
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Decade'] = (data['Year'] // 10) * 10
    data.drop(columns=['Date'], inplace=True)

    # Features and target
    X = data.drop(columns=['Anomaly'])
    y = data['Anomaly']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Choose model
    model_choice = st.radio("Select Model", ['Random Forest', 'Linear Regression'])

    if model_choice == 'Random Forest':
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
        ])
    else:
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ])

    # Train
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # Evaluation
    st.subheader("Model Evaluation")
    st.write(f"**MAE:** {mean_absolute_error(y_test, preds):.4f}")
    st.write(f"**RMSE:** {np.sqrt(mean_squared_error(y_test, preds)):.4f}")
    st.write(f"**R² Score:** {r2_score(y_test, preds):.4f}")

    # Feature Importance (if RF)
    if model_choice == 'Random Forest':
        importances = model.named_steps['regressor'].feature_importances_
        feature_names = X.columns
        imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance')
        
        st.subheader("Feature Importance")
        fig, ax = plt.subplots()
        imp_df.plot.barh(x='Feature', y='Importance', ax=ax, legend=False)
        st.pyplot(fig)

    # Actual vs Predicted Plot
    st.subheader("Actual vs Predicted")
    plot_df = pd.DataFrame({'Actual': y_test.values, 'Predicted': preds}).reset_index(drop=True)
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(plot_df['Actual'], label='Actual', marker='o')
    ax2.plot(plot_df['Predicted'], label='Predicted', marker='x')
    ax2.set_title("Actual vs Predicted Anomalies")
    ax2.legend()
    st.pyplot(fig2)

    # Trend Plot
    st.subheader("Anomaly Trend by Decade")
    trend_df = data.groupby('Decade')['Anomaly'].mean().reset_index()
    fig3, ax3 = plt.subplots()
    sns.lineplot(data=trend_df, x='Decade', y='Anomaly', marker='o', ax=ax3)
    ax3.set_title("Average Anomaly per Decade")
    st.pyplot(fig3)


