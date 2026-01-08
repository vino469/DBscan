import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import seaborn as sns

st.title("🌀 DBSCAN Clustering App")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
        
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        if not numeric_cols:
            st.warning("No numeric columns found for clustering.")
        else:
            st.subheader("Select Columns for Clustering")
            selected_cols = st.multiselect("Choose columns", numeric_cols, default=numeric_cols)
            
            if len(selected_cols) >= 2:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(df[selected_cols])
                
                eps = st.slider("Epsilon (eps)", 0.1, 10.0, 0.5)
                min_samples = st.slider("Min Samples", 1, 20, 5)
                
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                clusters = dbscan.fit_predict(X_scaled)
                
                df['Cluster'] = clusters
                st.subheader("Clustered Data")
                st.dataframe(df.head(10))
                
                st.subheader("Cluster Plot")
                plt.figure(figsize=(8,5))
                sns.scatterplot(x=df[selected_cols[0]], y=df[selected_cols[1]],
                                hue=df['Cluster'], palette="tab10", s=100)
                plt.title("DBSCAN Clustering")
                st.pyplot(plt)
            else:
                st.info("Select at least 2 numeric columns for clustering.")
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Please upload a CSV file to start DBSCAN clustering.")
