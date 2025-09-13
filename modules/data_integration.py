import pandas as pd
import numpy as np
from datetime import datetime
import os

class DataIntegrator:
    def __init__(self):
        self.oceanographic_data = None
        self.fisheries_data = None
        self.edna_data = None
        self.merged_data = None
    
    def load_sample_data(self):
        """Load sample CSV data from the data directory"""
        try:
            # Load the three CSV files
            self.oceanographic_data = pd.read_csv('data/oceanographic.csv')
            self.fisheries_data = pd.read_csv('data/fisheries.csv')
            self.edna_data = pd.read_csv('data/edna.csv')
            
            # Process and merge data
            return self._process_and_merge()
            
        except Exception as e:
            raise Exception(f"Error loading sample data: {str(e)}")
    
    def load_uploaded_data(self, uploaded_files):
        """Load data from uploaded CSV files"""
        try:
            # Initialize data containers
            data_dict = {}
            
            # Process uploaded files
            for file in uploaded_files:
                df = pd.read_csv(file)
                filename = file.name.lower()
                
                if 'oceanographic' in filename:
                    data_dict['oceanographic'] = df
                elif 'fisheries' in filename:
                    data_dict['fisheries'] = df
                elif 'edna' in filename:
                    data_dict['edna'] = df
            
            # Validate that all required files are present
            if len(data_dict) != 3:
                raise ValueError("Please upload exactly 3 files: oceanographic.csv, fisheries.csv, and edna.csv")
            
            self.oceanographic_data = data_dict['oceanographic']
            self.fisheries_data = data_dict['fisheries']
            self.edna_data = data_dict['edna']
            
            # Process and merge data
            return self._process_and_merge()
            
        except Exception as e:
            raise Exception(f"Error processing uploaded data: {str(e)}")
    
    def _process_and_merge(self):
        """Process and merge the three datasets"""
        try:
            # Convert date columns to datetime
            self.oceanographic_data['date'] = pd.to_datetime(self.oceanographic_data['date'])
            self.fisheries_data['date'] = pd.to_datetime(self.fisheries_data['date'])
            self.edna_data['date'] = pd.to_datetime(self.edna_data['date'])
            
            # Validate required columns
            self._validate_columns()
            
            # Merge datasets on date and location
            merged = self.oceanographic_data.merge(
                self.fisheries_data, 
                on=['date', 'location'], 
                how='inner'
            )
            
            merged = merged.merge(
                self.edna_data, 
                on=['date', 'location'], 
                how='inner'
            )
            
            # Clean missing values
            merged = self._clean_missing_values(merged)
            
            # Add derived features
            merged = self._add_derived_features(merged)
            
            self.merged_data = merged
            return merged
            
        except Exception as e:
            raise Exception(f"Error processing data: {str(e)}")
    
    def _validate_columns(self):
        """Validate that required columns are present in each dataset"""
        required_oceanographic = ['date', 'location', 'temperature', 'salinity', 'oxygen']
        required_fisheries = ['date', 'location', 'fish_count', 'species_name']
        required_edna = ['date', 'location', 'biodiversity_index', 'species_detected']
        
        for col in required_oceanographic:
            if col not in self.oceanographic_data.columns:
                raise ValueError(f"Missing column '{col}' in oceanographic data")
        
        for col in required_fisheries:
            if col not in self.fisheries_data.columns:
                raise ValueError(f"Missing column '{col}' in fisheries data")
        
        for col in required_edna:
            if col not in self.edna_data.columns:
                raise ValueError(f"Missing column '{col}' in eDNA data")
    
    def _clean_missing_values(self, data):
        """Clean missing values using appropriate strategies"""
        # Fill numeric columns with median
        numeric_columns = ['temperature', 'salinity', 'oxygen', 'fish_count', 'biodiversity_index', 'species_detected']
        
        for col in numeric_columns:
            if col in data.columns:
                data[col] = data[col].fillna(data[col].median())
        
        # Fill categorical columns with mode
        categorical_columns = ['species_name']
        
        for col in categorical_columns:
            if col in data.columns:
                data[col] = data[col].fillna(data[col].mode()[0] if not data[col].mode().empty else 'Unknown')
        
        return data
    
    def _add_derived_features(self, data):
        """Add derived features for enhanced analysis"""
        # Temperature-Salinity ratio
        data['temp_salinity_ratio'] = data['temperature'] / data['salinity']
        
        # Oxygen efficiency (oxygen per species)
        data['oxygen_efficiency'] = data['oxygen'] / (data['species_detected'] + 1)  # +1 to avoid division by zero
        
        # Fish density (fish per biodiversity index)
        data['fish_density'] = data['fish_count'] / (data['biodiversity_index'] + 1)
        
        # Biodiversity hotspot indicator (above 75th percentile)
        biodiversity_threshold = data['biodiversity_index'].quantile(0.75)
        data['is_hotspot'] = (data['biodiversity_index'] > biodiversity_threshold).astype(int)
        
        # Season indicator
        data['month'] = data['date'].dt.month
        data['season'] = data['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Fall', 10: 'Fall', 11: 'Fall'
        })
        
        return data
    
    def get_data_summary(self):
        """Return a summary of the merged dataset"""
        if self.merged_data is None:
            return "No data loaded"
        
        summary = {
            'total_records': len(self.merged_data),
            'unique_locations': self.merged_data['location'].nunique(),
            'date_range': {
                'start': self.merged_data['date'].min(),
                'end': self.merged_data['date'].max()
            },
            'missing_values': self.merged_data.isnull().sum().to_dict(),
            'numeric_summary': self.merged_data.describe().to_dict()
        }
        
        return summary
