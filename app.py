import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from modules.data_integration import DataIntegrator
from modules.ml_models import MLPredictor
from modules.visualizations import Visualizer
from modules.maps import MapGenerator
from openai import OpenAI
import os

# Configure page
st.set_page_config(
    page_title="AI Oceanographic Platform",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #2c3e50;
    margin-bottom: 1rem;
}
.metric-card {
    background-color: #f8f9fa;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
.alert-danger {
    background-color: #f8d7da;
    color: #721c24;
    padding: 1rem;
    border-radius: 0.5rem;
    border: 1px solid #f5c6cb;
}
.alert-success {
    background-color: #d4edda;
    color: #155724;
    padding: 1rem;
    border-radius: 0.5rem;
    border: 1px solid #c3e6cb;
}
.chat-container {
    max-height: 600px;
    overflow-y: auto;
    padding: 1rem;
    border-radius: 0.5rem;
    background-color: #f9f9f9;
}
.message {
    display: flex;
    align-items: flex-start;
    margin-bottom: 1rem;
}
.avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: #e0e0e0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-right: 0.5rem;
    font-size: 1.2rem;
}
.user-bubble, .bot-bubble {
    max-width: 75%;
    padding: 0.75rem 1rem;
    border-radius: 1rem;
    font-size: 0.95rem;
    line-height: 1.4;
}
.user-bubble {
    background: #0078ff;
    color: white;
    margin-left: auto;
    border-bottom-right-radius: 0.3rem;
}
.bot-bubble {
    background: #e5e5ea;
    color: black;
    margin-right: auto;
    border-bottom-left-radius: 0.3rem;
}

</style>
""", unsafe_allow_html=True)

def main():
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
        st.session_state.ml_trained = False
    
    # Sidebar
    st.sidebar.markdown("## 🌊 AI Oceanographic Platform")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 Project Info")
    st.sidebar.markdown("""
    **Theme:** Tech for Climate Action
    
    **Goal:** Integrate oceanographic, fisheries, and eDNA data to predict fish abundance & biodiversity hotspots using ML.
    
    **Team:** AI Climate Action Squad
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔧 Data Management")
    
    uploaded_files = st.sidebar.file_uploader(
        "Upload your CSV files",
        type=['csv'],
        accept_multiple_files=True,
        help="Upload oceanographic.csv, fisheries.csv, and edna.csv"
    )
    use_sample_data = st.sidebar.button("Use Sample Data")
    
    st.markdown('<h1 class="main-header">🌊 AI-Driven Oceanographic Platform</h1>', unsafe_allow_html=True)

    # Landing page content
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        ### 🎯 Problem Statement
        Climate change and overfishing threaten marine ecosystems. We need intelligent tools to monitor ocean health and predict biodiversity risks.
        
        ### 💡 Our Solution
        An AI-powered platform that integrates oceanographic, fisheries, and environmental DNA (eDNA) data to:
        - Predict fish abundance using machine learning
        - Identify biodiversity hotspots
        - Generate early warning alerts for overfishing risks
        - Provide actionable sustainability recommendations
        """)
    
    # Initialize data integrator
    data_integrator = DataIntegrator()
    
    if use_sample_data or uploaded_files:
        if use_sample_data:
            try:
                merged_data = data_integrator.load_sample_data()
                st.session_state.data_loaded = True
                st.session_state.merged_data = merged_data
                st.success("✅ Sample data loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading sample data: {str(e)}")
                return
        elif uploaded_files and len(uploaded_files) == 3:
            try:
                merged_data = data_integrator.load_uploaded_data(uploaded_files)
                st.session_state.data_loaded = True
                st.session_state.merged_data = merged_data
                st.success("✅ Uploaded data processed successfully!")
            except Exception as e:
                st.error(f"❌ Error processing uploaded data: {str(e)}")
                return
        else:
            st.warning("⚠️ Please upload exactly 3 CSV files (oceanographic, fisheries, eDNA)")
            return
    
    if not st.session_state.data_loaded:
        st.info("👆 Please use sample data or upload your CSV files to begin analysis")
        return
    
    # Train ML models
    if not st.session_state.ml_trained:
        with st.spinner("🤖 Training ML models..."):
            ml_predictor = MLPredictor()
            ml_predictor.train_models(st.session_state.merged_data)
            st.session_state.ml_predictor = ml_predictor
            st.session_state.ml_trained = True
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Data Overview", 
        "📈 Visualizations", 
        "🌍 Maps", 
        "🤖 AI Predictions", 
        "🚨 Alerts",
        "💬 AI Chatbot"
    ])
    
    with tab1:
        show_data_overview(st.session_state.merged_data)
    with tab2:
        show_visualizations(st.session_state.merged_data)
    with tab3:
        show_maps(st.session_state.merged_data)
    with tab4:
        show_predictions(st.session_state.ml_predictor, st.session_state.merged_data)
    with tab5:
        show_alerts(st.session_state.ml_predictor, st.session_state.merged_data)
    with tab6:
        show_chatbot()

# ------------------ EXISTING FUNCTIONS ------------------

def show_data_overview(data):
    st.markdown('<h2 class="sub-header">📊 Dataset Overview</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Unique Locations", data['location'].nunique())
    with col3:
        st.metric("Date Range", f"{data['date'].dt.date.min()} to {data['date'].dt.date.max()}")
    with col4:
        st.metric("Avg Fish Count", f"{data['fish_count'].mean():.1f}")
    
    st.subheader("📋 Merged Dataset Preview")
    st.dataframe(data.head(20), use_container_width=True)
    
    st.subheader("🔍 Data Quality Metrics")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Missing Values:**")
        missing_data = data.isnull().sum()
        st.dataframe(missing_data[missing_data > 0], use_container_width=True)
    with col2:
        st.write("**Statistical Summary:**")
        st.dataframe(data.describe(), use_container_width=True)

def show_visualizations(data):
    st.markdown('<h2 class="sub-header">📈 Data Visualizations</h2>', unsafe_allow_html=True)
    visualizer = Visualizer()
    st.subheader("🌡️ Temperature vs Fish Abundance")
    fig1 = visualizer.plot_temperature_fish_relationship(data)
    st.plotly_chart(fig1, use_container_width=True)
    st.subheader("🐟 Species Distribution")
    fig2 = visualizer.plot_species_distribution(data)
    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("🌿 Biodiversity Index Trends")
    fig3 = visualizer.plot_biodiversity_trends(data)
    st.plotly_chart(fig3, use_container_width=True)
    st.subheader("🔗 Feature Correlations")
    fig4 = visualizer.plot_correlation_heatmap(data)
    st.plotly_chart(fig4, use_container_width=True)

def show_maps(data):
    st.markdown('<h2 class="sub-header">🌍 Interactive Maps</h2>', unsafe_allow_html=True)
    map_generator = MapGenerator()
    st.subheader("🗺️ Biodiversity Hotspots")
    hotspot_map = map_generator.create_hotspot_map(data)
    st.components.v1.html(hotspot_map._repr_html_(), height=600)
    st.subheader("🐠 Fish Abundance Distribution")
    abundance_map = map_generator.create_abundance_map(data)
    st.components.v1.html(abundance_map._repr_html_(), height=600)

def show_predictions(ml_predictor, data):
    st.markdown('<h2 class="sub-header">🤖 AI Predictions</h2>', unsafe_allow_html=True)
    st.subheader("📊 Model Performance")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Fish Abundance R²", f"{ml_predictor.fish_model_score:.3f}")
    with col2:
        st.metric("Hotspot Classification Accuracy", f"{ml_predictor.hotspot_model_score:.3f}")
    
    st.subheader("🔮 Make Predictions")
    col1, col2, col3 = st.columns(3)
    with col1:
        temperature = st.slider("Temperature (°C)", float(data['temperature'].min()), float(data['temperature'].max()), float(data['temperature'].mean()))
        salinity = st.slider("Salinity (PSU)", float(data['salinity'].min()), float(data['salinity'].max()), float(data['salinity'].mean()))
    with col2:
        oxygen = st.slider("Oxygen (mg/L)", float(data['oxygen'].min()), float(data['oxygen'].max()), float(data['oxygen'].mean()))
        biodiversity_index = st.slider("Biodiversity Index", float(data['biodiversity_index'].min()), float(data['biodiversity_index'].max()), float(data['biodiversity_index'].mean()))
    with col3:
        species_detected = st.slider("Species Detected", int(data['species_detected'].min()), int(data['species_detected'].max()), int(data['species_detected'].mean()))
    
    if st.button("🚀 Generate Predictions", type="primary"):
        fish_prediction = ml_predictor.predict_fish_abundance(temperature, salinity, oxygen, biodiversity_index, species_detected)
        hotspot_prediction = ml_predictor.predict_hotspot(temperature, salinity, oxygen, biodiversity_index, species_detected)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""<div class="metric-card"><h3>🐟 Predicted Fish Count</h3><h2>{fish_prediction:.0f}</h2></div>""", unsafe_allow_html=True)
        with col2:
            hotspot_text = "Yes" if hotspot_prediction else "No"
            hotspot_color = "#e74c3c" if hotspot_prediction else "#27ae60"
            st.markdown(f"""<div class="metric-card"><h3>🌿 Biodiversity Hotspot</h3><h2 style="color: {hotspot_color}">{hotspot_text}</h2></div>""", unsafe_allow_html=True)
        if st.button("📥 Export Prediction Results"):
            prediction_data = pd.DataFrame({
                'temperature': [temperature],
                'salinity': [salinity],
                'oxygen': [oxygen],
                'biodiversity_index': [biodiversity_index],
                'species_detected': [species_detected],
                'predicted_fish_count': [fish_prediction],
                'is_hotspot': [hotspot_prediction]
            })
            csv = prediction_data.to_csv(index=False)
            st.download_button("Download CSV", csv, "prediction_results.csv", "text/csv")

def show_alerts(ml_predictor, data):
    st.markdown('<h2 class="sub-header">🚨 Environmental Alerts</h2>', unsafe_allow_html=True)
    low_fish_threshold = data['fish_count'].quantile(0.2)
    recent_data = data.tail(10)
    st.subheader("⚠️ Current Risk Assessment")
    alerts_found = False
    for _, row in recent_data.iterrows():
        if row['fish_count'] < low_fish_threshold:
            alerts_found = True
            st.markdown(f"""<div class="alert-danger"><h4>🚨 Overfishing Risk Detected</h4><p><strong>Location:</strong> {row['location']}</p><p><strong>Date:</strong> {row['date'].strftime('%Y-%m-%d')}</p><p><strong>Fish Count:</strong> {row['fish_count']:.0f} (Below threshold: {low_fish_threshold:.0f})</p><p><strong>Recommendation:</strong> Implement fishing restrictions and monitor recovery</p></div>""", unsafe_allow_html=True)
        hotspot_pred = ml_predictor.predict_hotspot(row['temperature'], row['salinity'], row['oxygen'], row['biodiversity_index'], row['species_detected'])
        if hotspot_pred and row['fish_count'] < data['fish_count'].mean():
            alerts_found = True
            st.markdown(f"""<div class="alert-danger"><h4>🌿 Biodiversity Hotspot at Risk</h4><p><strong>Location:</strong> {row['location']}</p><p><strong>Date:</strong> {row['date'].strftime('%Y-%m-%d')}</p><p><strong>Issue:</strong> High biodiversity area with declining fish populations</p><p><strong>Recommendation:</strong> Establish marine protected area immediately</p></div>""", unsafe_allow_html=True)
    if not alerts_found:
        st.markdown("""<div class="alert-success"><h4>✅ No Critical Alerts</h4><p>All monitored locations are within normal parameters.</p></div>""", unsafe_allow_html=True)
    st.subheader("🌱 Sustainability Recommendations")
    recommendations = [
        "🛡️ **Marine Protected Areas**: Establish no-fishing zones in high biodiversity areas",
        "📊 **Quota Management**: Implement science-based fishing quotas based on AI predictions",
        "🔄 **Rotation Fishing**: Allow ecosystem recovery through seasonal fishing restrictions",
        "🌊 **Habitat Restoration**: Restore coastal habitats to support fish populations",
        "📱 **Real-time Monitoring**: Deploy IoT sensors for continuous ocean health tracking",
        "🤝 **Community Engagement**: Involve local communities in sustainable fishing practices"
    ]
    for rec in recommendations:
        st.markdown(rec)
    st.subheader("🚀 Future Development")
    future_features = [
        "🛰️ **Satellite Integration**: Real-time ocean data from satellite APIs",
        "🔬 **IoT Buoys**: Live eDNA sampling and transmission",
        "☁️ **Cloud Platform**: Scalable global research collaboration",
        "📲 **Mobile App**: Field data collection for researchers",
        "🌐 **API Integration**: Connect with global ocean databases"
    ]
    for feature in future_features:
        st.markdown(feature)

# ------------------ NEW CHATBOT ------------------
import requests
   

def show_chatbot():
    st.markdown("## 💬 AI Chatbot Assistant")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hello! I'm here to help with oceanographic analysis."}
        ]

    # Show chat messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Type your message..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Prepare request to Ollama Serve
        url = "http://localhost:11434/v1/chat/completions"  # adjust if different in your setup

        headers = {
            "Content-Type": "application/json"
            # Add auth headers if your server requires
        }

        payload = {
            "model": "llama-3.2-1b-npu2",  # your actual model name on Ollama Serve
            "messages": st.session_state.chat_history,
            "temperature": 0.5
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            resp_json = response.json()
            # Extract assistant reply - Ollama Serve format assumed similar to OpenAI
            reply = resp_json['choices'][0]['message']['content']
        except Exception as e:
            reply = f"⚠️ Error contacting AI server: {e}"

        # Add assistant message
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []


if __name__ == "__main__":
    main()
