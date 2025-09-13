# AI Oceanographic Platform

## Overview

An AI-driven platform for oceanographic, fisheries, and eDNA insights designed for climate action. The application integrates three types of marine data (oceanographic conditions, fisheries counts, and environmental DNA biodiversity metrics) to predict fish abundance and identify biodiversity hotspots using machine learning. Built as a Streamlit web application, it provides interactive visualizations, predictive analytics, and geographical mapping for marine conservation and research purposes.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit for rapid prototyping and deployment
- **Visualization**: Plotly for interactive charts and Folium for geographical mapping
- **Layout**: Wide layout with expandable sidebar for controls and navigation
- **Styling**: Custom CSS for enhanced UI with marine-themed color schemes

### Data Processing Architecture
- **Data Integration**: Modular approach with dedicated `DataIntegrator` class
- **File Support**: CSV file upload and processing with sample data fallback
- **Data Merging**: Join operations on date and location keys across three data sources
- **Data Cleaning**: Automated handling of missing values using statistical imputation

### Machine Learning Architecture
- **Prediction Models**: 
  - Random Forest Regressor for fish abundance prediction
  - Logistic Regression for biodiversity hotspot classification
- **Feature Engineering**: Standardized scaling of oceanographic and biodiversity features
- **Model Evaluation**: R² score for regression and accuracy metrics for classification
- **Training Pipeline**: Automated train-test split with cross-validation

### Visualization Architecture
- **Interactive Charts**: Plotly-based scatter plots, bar charts, and correlation matrices
- **Geographical Mapping**: Folium integration for location-based hotspot visualization
- **Real-time Updates**: Dynamic chart updates based on user inputs and predictions

### Data Schema
- **Oceanographic Data**: date, location, temperature, salinity, oxygen levels
- **Fisheries Data**: date, location, fish_count, species_name
- **eDNA Data**: date, location, biodiversity_index, species_detected

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework for dashboard creation
- **Pandas & NumPy**: Data manipulation and numerical computing
- **Scikit-learn**: Machine learning models and preprocessing utilities

### Visualization Libraries
- **Plotly Express & Graph Objects**: Interactive plotting and dashboard components
- **Folium**: Geographical mapping and location-based visualizations
- **Seaborn & Matplotlib**: Statistical plotting support

### Machine Learning Stack
- **RandomForestRegressor**: Primary model for fish abundance prediction
- **LogisticRegression**: Classification model for hotspot identification
- **StandardScaler**: Feature normalization and preprocessing
- **Joblib**: Model serialization and persistence

### Data Sources
- **CSV Files**: Three primary datasets for oceanographic, fisheries, and eDNA data
- **Sample Data**: Built-in mock datasets for demonstration purposes
- **File Upload**: Support for user-provided CSV data through Streamlit interface