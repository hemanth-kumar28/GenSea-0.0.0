import folium
from folium import plugins
import pandas as pd
import numpy as np

class MapGenerator:
    def __init__(self):
        # Define location coordinates (approximate)
        self.location_coords = {
            'Great_Barrier_Reef': [-16.2839, 145.7781],
            'Monterey_Bay': [36.6002, -121.8947],
            'North_Sea': [56.0000, 3.0000],
            'Gulf_of_Mexico': [25.0000, -90.0000],
            'Caribbean_Sea': [15.0000, -75.0000]
        }
        
        # Color schemes
        self.risk_colors = {
            'low': '#27ae60',      # Green
            'medium': '#f39c12',   # Orange
            'high': '#e74c3c'      # Red
        }
    
    def create_hotspot_map(self, data):
        """Create map showing biodiversity hotspots with risk indicators"""
        # Calculate center point for map
        center_lat = np.mean([coord[0] for coord in self.location_coords.values()])
        center_lon = np.mean([coord[1] for coord in self.location_coords.values()])
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=2,
            tiles='OpenStreetMap'
        )
        
        # Group data by location and calculate metrics
        location_summary = data.groupby('location').agg({
            'biodiversity_index': 'mean',
            'fish_count': 'mean',
            'species_detected': 'mean',
            'temperature': 'mean',
            'salinity': 'mean',
            'oxygen': 'mean'
        }).reset_index()
        
        # Add markers for each location
        for _, row in location_summary.iterrows():
            location = row['location']
            
            if location not in self.location_coords:
                continue
            
            coords = self.location_coords[location]
            
            # Determine risk level based on biodiversity and fish count
            biodiversity_percentile = (row['biodiversity_index'] - data['biodiversity_index'].min()) / (data['biodiversity_index'].max() - data['biodiversity_index'].min())
            fish_percentile = (row['fish_count'] - data['fish_count'].min()) / (data['fish_count'].max() - data['fish_count'].min())
            
            # Risk calculation (lower fish count + lower biodiversity = higher risk)
            risk_score = 1 - (biodiversity_percentile + fish_percentile) / 2
            
            if risk_score > 0.6:
                risk_level = 'high'
                marker_color = self.risk_colors['high']
                marker_size = 15
            elif risk_score > 0.3:
                risk_level = 'medium'
                marker_color = self.risk_colors['medium']
                marker_size = 12
            else:
                risk_level = 'low'
                marker_color = self.risk_colors['low']
                marker_size = 10
            
            # Create popup content
            popup_content = f"""
            <div style="width: 250px;">
                <h4 style="color: {marker_color}; margin-bottom: 10px;">
                    🌊 {location.replace('_', ' ')}
                </h4>
                <hr style="margin: 5px 0;">
                <p><strong>🌿 Biodiversity Index:</strong> {row['biodiversity_index']:.2f}</p>
                <p><strong>🐟 Avg Fish Count:</strong> {row['fish_count']:.0f}</p>
                <p><strong>🔬 Species Detected:</strong> {row['species_detected']:.0f}</p>
                <p><strong>🌡️ Avg Temperature:</strong> {row['temperature']:.1f}°C</p>
                <p><strong>🧂 Avg Salinity:</strong> {row['salinity']:.1f} PSU</p>
                <p><strong>💨 Avg Oxygen:</strong> {row['oxygen']:.1f} mg/L</p>
                <hr style="margin: 5px 0;">
                <p style="color: {marker_color}; font-weight: bold;">
                    🚨 Risk Level: {risk_level.upper()}
                </p>
            </div>
            """
            
            # Add marker
            folium.CircleMarker(
                location=coords,
                radius=marker_size,
                popup=folium.Popup(popup_content, max_width=300),
                color='white',
                weight=2,
                fillColor=marker_color,
                fillOpacity=0.8,
                tooltip=f"{location.replace('_', ' ')} - {risk_level.title()} Risk"
            ).add_to(m)
            
            # Add heat circle for visualization
            folium.Circle(
                location=coords,
                radius=50000 * (1 + risk_score),  # Larger circle for higher risk
                color=marker_color,
                weight=1,
                fillOpacity=0.1,
                fillColor=marker_color
            ).add_to(m)
        
        # Add legend
        legend_html = f"""
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 200px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px;">
        <h4>🗺️ Risk Level Legend</h4>
        <p><span style="color: {self.risk_colors['low']};">●</span> Low Risk - Healthy Ecosystem</p>
        <p><span style="color: {self.risk_colors['medium']};">●</span> Medium Risk - Monitor Closely</p>
        <p><span style="color: {self.risk_colors['high']};">●</span> High Risk - Immediate Action</p>
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))
        
        return m
    
    def create_abundance_map(self, data):
        """Create map showing fish abundance distribution"""
        # Calculate center point for map
        center_lat = np.mean([coord[0] for coord in self.location_coords.values()])
        center_lon = np.mean([coord[1] for coord in self.location_coords.values()])
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=2,
            tiles='CartoDB positron'
        )
        
        # Group data by location and calculate metrics
        location_summary = data.groupby('location').agg({
            'fish_count': ['mean', 'std', 'count'],
            'species_name': lambda x: ', '.join(x.unique()),
            'biodiversity_index': 'mean',
            'temperature': 'mean'
        }).reset_index()
        
        # Flatten column names
        location_summary.columns = ['location', 'avg_fish_count', 'std_fish_count', 'data_points', 'species_list', 'avg_biodiversity', 'avg_temperature']
        
        # Create color scale based on fish abundance
        min_fish = location_summary['avg_fish_count'].min()
        max_fish = location_summary['avg_fish_count'].max()
        
        # Add markers for each location
        for _, row in location_summary.iterrows():
            location = row['location']
            
            if location not in self.location_coords:
                continue
            
            coords = self.location_coords[location]
            
            # Normalize fish count for color scaling
            fish_normalized = (row['avg_fish_count'] - min_fish) / (max_fish - min_fish)
            
            # Color based on abundance (green = high, red = low)
            if fish_normalized > 0.7:
                marker_color = '#27ae60'  # Green
                abundance_level = 'High'
            elif fish_normalized > 0.4:
                marker_color = '#f39c12'  # Orange
                abundance_level = 'Medium'
            else:
                marker_color = '#e74c3c'  # Red
                abundance_level = 'Low'
            
            # Marker size based on abundance
            marker_size = 8 + (fish_normalized * 12)
            
            # Create popup content
            popup_content = f"""
            <div style="width: 280px;">
                <h4 style="color: {marker_color}; margin-bottom: 10px;">
                    🐠 {location.replace('_', ' ')} Fish Abundance
                </h4>
                <hr style="margin: 5px 0;">
                <p><strong>🐟 Average Fish Count:</strong> {row['avg_fish_count']:.0f} ± {row['std_fish_count']:.0f}</p>
                <p><strong>📊 Data Points:</strong> {row['data_points']}</p>
                <p><strong>🌿 Biodiversity Index:</strong> {row['avg_biodiversity']:.2f}</p>
                <p><strong>🌡️ Average Temperature:</strong> {row['avg_temperature']:.1f}°C</p>
                <hr style="margin: 5px 0;">
                <p><strong>🐠 Species Present:</strong></p>
                <p style="font-size: 12px; font-style: italic;">{row['species_list']}</p>
                <hr style="margin: 5px 0;">
                <p style="color: {marker_color}; font-weight: bold;">
                    📈 Abundance Level: {abundance_level}
                </p>
            </div>
            """
            
            # Add marker
            folium.CircleMarker(
                location=coords,
                radius=marker_size,
                popup=folium.Popup(popup_content, max_width=350),
                color='white',
                weight=2,
                fillColor=marker_color,
                fillOpacity=0.8,
                tooltip=f"{location.replace('_', ' ')} - {abundance_level} Abundance"
            ).add_to(m)
            
            # Add abundance visualization circle
            folium.Circle(
                location=coords,
                radius=30000 * (1 + fish_normalized),
                color=marker_color,
                weight=1,
                fillOpacity=0.15,
                fillColor=marker_color
            ).add_to(m)
        
        # Add abundance legend
        legend_html = f"""
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 220px; height: 130px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px;">
        <h4>🐠 Fish Abundance Legend</h4>
        <p><span style="color: #27ae60;">●</span> High Abundance (&gt;70th percentile)</p>
        <p><span style="color: #f39c12;">●</span> Medium Abundance (40-70th percentile)</p>
        <p><span style="color: #e74c3c;">●</span> Low Abundance (&lt;40th percentile)</p>
        <p style="font-size: 12px; font-style: italic;">Circle size = relative abundance</p>
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))
        
        return m
    
    def create_temporal_heatmap(self, data):
        """Create heatmap showing temporal patterns in fish abundance"""
        # This would create an advanced heatmap overlay
        # For now, we'll create a simpler version showing seasonal patterns
        
        center_lat = np.mean([coord[0] for coord in self.location_coords.values()])
        center_lon = np.mean([coord[1] for coord in self.location_coords.values()])
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=2,
            tiles='CartoDB dark_matter'
        )
        
        # Add heat map data
        heat_data = []
        
        for _, row in data.iterrows():
            location = row['location']
            if location in self.location_coords:
                coords = self.location_coords[location]
                # Use fish count as intensity
                intensity = row['fish_count'] / data['fish_count'].max()
                heat_data.append([coords[0], coords[1], intensity])
        
        # Add heat map layer
        if heat_data:
            plugins.HeatMap(heat_data, radius=50, max_zoom=10).add_to(m)
        
        return m
