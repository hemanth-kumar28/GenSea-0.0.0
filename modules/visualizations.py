import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

class Visualizer:
    def __init__(self):
        # Set color palette
        self.color_palette = px.colors.qualitative.Set3
        self.primary_color = '#1f77b4'
    
    def plot_temperature_fish_relationship(self, data):
        """Create scatter plot showing relationship between temperature and fish count"""
        fig = px.scatter(
            data, 
            x='temperature', 
            y='fish_count',
            color='location',
            size='biodiversity_index',
            hover_data=['salinity', 'oxygen', 'species_detected'],
            title='🌡️ Temperature vs Fish Abundance',
            labels={
                'temperature': 'Temperature (°C)',
                'fish_count': 'Fish Count',
                'biodiversity_index': 'Biodiversity Index'
            }
        )
        
        # Add trend line
        fig.add_traces(
            px.scatter(data, x='temperature', y='fish_count', trendline='ols').data[1:]
        )
        
        fig.update_layout(
            height=500,
            showlegend=True,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_species_distribution(self, data):
        """Create bar chart showing species distribution across locations"""
        species_summary = data.groupby(['location', 'species_name']).agg({
            'fish_count': 'mean',
            'biodiversity_index': 'mean'
        }).reset_index()
        
        fig = px.bar(
            species_summary,
            x='location',
            y='fish_count',
            color='species_name',
            title='🐟 Average Fish Count by Location and Species',
            labels={
                'fish_count': 'Average Fish Count',
                'location': 'Location',
                'species_name': 'Species'
            }
        )
        
        fig.update_layout(
            height=500,
            xaxis_tickangle=-45,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_biodiversity_trends(self, data):
        """Create line plot showing biodiversity trends over time"""
        # Group by date and location
        biodiversity_trends = data.groupby(['date', 'location']).agg({
            'biodiversity_index': 'mean',
            'species_detected': 'mean'
        }).reset_index()
        
        fig = px.line(
            biodiversity_trends,
            x='date',
            y='biodiversity_index',
            color='location',
            title='🌿 Biodiversity Index Trends Over Time',
            labels={
                'date': 'Date',
                'biodiversity_index': 'Biodiversity Index',
                'location': 'Location'
            }
        )
        
        fig.update_layout(
            height=500,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_correlation_heatmap(self, data):
        """Create correlation heatmap for numeric features"""
        # Select numeric columns
        numeric_cols = [
            'temperature', 'salinity', 'oxygen', 
            'fish_count', 'biodiversity_index', 'species_detected'
        ]
        
        # Calculate correlation matrix
        corr_matrix = data[numeric_cols].corr()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='🔗 Feature Correlation Matrix',
            height=500,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_environmental_conditions(self, data):
        """Create subplot showing multiple environmental conditions"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Temperature Distribution', 'Salinity Distribution', 
                           'Oxygen Levels', 'Species Detection'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Temperature histogram
        fig.add_trace(
            go.Histogram(x=data['temperature'], name='Temperature', nbinsx=20),
            row=1, col=1
        )
        
        # Salinity histogram
        fig.add_trace(
            go.Histogram(x=data['salinity'], name='Salinity', nbinsx=20),
            row=1, col=2
        )
        
        # Oxygen box plot by location
        for i, location in enumerate(data['location'].unique()):
            location_data = data[data['location'] == location]
            fig.add_trace(
                go.Box(y=location_data['oxygen'], name=location),
                row=2, col=1
            )
        
        # Species detected scatter
        fig.add_trace(
            go.Scatter(
                x=data['biodiversity_index'], 
                y=data['species_detected'],
                mode='markers',
                name='Species vs Biodiversity'
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=600,
            showlegend=False,
            title_text="🌊 Environmental Conditions Overview"
        )
        
        return fig
    
    def plot_risk_assessment(self, data):
        """Create visualization for risk assessment"""
        # Calculate risk metrics
        data_with_risk = data.copy()
        
        # Define risk thresholds
        low_fish_threshold = data['fish_count'].quantile(0.25)
        high_biodiversity_threshold = data['biodiversity_index'].quantile(0.75)
        
        # Calculate risk scores
        data_with_risk['overfishing_risk'] = (data['fish_count'] < low_fish_threshold).astype(int)
        data_with_risk['biodiversity_risk'] = (data['biodiversity_index'] < data['biodiversity_index'].mean()).astype(int)
        
        # Create risk summary
        risk_summary = data_with_risk.groupby('location').agg({
            'overfishing_risk': 'mean',
            'biodiversity_risk': 'mean',
            'fish_count': 'mean',
            'biodiversity_index': 'mean'
        }).reset_index()
        
        # Create bubble chart
        fig = px.scatter(
            risk_summary,
            x='overfishing_risk',
            y='biodiversity_risk',
            size='fish_count',
            color='biodiversity_index',
            hover_name='location',
            title='🚨 Risk Assessment by Location',
            labels={
                'overfishing_risk': 'Overfishing Risk (0-1)',
                'biodiversity_risk': 'Biodiversity Risk (0-1)',
                'fish_count': 'Average Fish Count',
                'biodiversity_index': 'Biodiversity Index'
            },
            color_continuous_scale='RdYlGn_r'
        )
        
        # Add risk zone annotations
        fig.add_shape(
            type="rect",
            x0=0.5, y0=0.5, x1=1, y1=1,
            fillcolor="red", opacity=0.1,
            line=dict(color="red", width=2, dash="dash")
        )
        
        fig.add_annotation(
            x=0.75, y=0.75,
            text="High Risk Zone",
            showarrow=False,
            font=dict(color="red", size=14, family="Arial Black")
        )
        
        fig.update_layout(
            height=500,
            font=dict(size=12)
        )
        
        return fig
    
    def plot_prediction_accuracy(self, actual, predicted, model_name):
        """Create scatter plot comparing actual vs predicted values"""
        fig = px.scatter(
            x=actual, 
            y=predicted,
            title=f'🎯 {model_name} - Actual vs Predicted',
            labels={
                'x': 'Actual Values',
                'y': 'Predicted Values'
            }
        )
        
        # Add perfect prediction line
        min_val = min(actual.min(), predicted.min())
        max_val = max(actual.max(), predicted.max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(color='red', dash='dash')
            )
        )
        
        fig.update_layout(
            height=400,
            font=dict(size=12)
        )
        
        return fig
