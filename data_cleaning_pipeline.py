import pandas as pd
import numpy as np

class DataCleaner:
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.df_cleaned = None
        self.stats_log = {}

    def load_data(self):
        """1. Data Audit: Load and check structure."""
        print("Loading data...")
        self.df = pd.read_csv(self.filepath)
        self.df_cleaned = self.df.copy()
        print(f"Initial Shape: {self.df.shape}")
        
        # Log Initial Stats
        self.stats_log['initial_rows'] = len(self.df)
        self.stats_log['initial_missing'] = self.df.isnull().sum().sum()
        
    def audit_data(self):
        """1. Data Audit: Dtypes and relationships."""
        print("\n--- 1. Data Audit ---")
        print(self.df.info())
        print("\nMissing Values per Column:")
        print(self.df.isnull().sum()[self.df.isnull().sum() > 0])
        
        # Check potential primary key (duplicates)
        duplicates = self.df.duplicated().sum()
        self.stats_log['duplicates'] = duplicates
        print(f"Duplicate Rows: {duplicates}")

    def clean_data(self):
        """2. Cleaning: Handling Missing Values & Outliers."""
        print("\n--- 2. Cleaning Process ---")
        
        # 2.1 Remove Duplicates
        if self.stats_log['duplicates'] > 0:
            self.df_cleaned = self.df_cleaned.drop_duplicates()
            print(f"Removed {self.stats_log['duplicates']} duplicate rows.")
            
        # 2.2 Handle Missing Values (Imputation/Deletion)
        # Strategy: mode for categorical, median for numerical (robust to outliers)
        for col in self.df_cleaned.columns:
            if self.df_cleaned[col].isnull().sum() > 0:
                if self.df_cleaned[col].dtype == 'object':
                    mode_val = self.df_cleaned[col].mode()[0]
                    self.df_cleaned[col] = self.df_cleaned[col].fillna(mode_val)
                    print(f"Imputed missing {col} with mode: {mode_val}")
                else:
                    median_val = self.df_cleaned[col].median()
                    self.df_cleaned[col] = self.df_cleaned[col].fillna(median_val)
                    print(f"Imputed missing {col} with median: {median_val}")

        # 2.3 Outlier Detection (Method: IQR)
        print("Detecting Outliers using IQR Method...")
        numeric_cols = self.df_cleaned.select_dtypes(include=[np.number]).columns
        
        total_outliers_removed = 0
        for col in numeric_cols:
            Q1 = self.df_cleaned[col].quantile(0.25)
            Q3 = self.df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Count outliers
            outliers = ((self.df_cleaned[col] < lower_bound) | (self.df_cleaned[col] > upper_bound)).sum()
            
            if outliers > 0:
                print(f" - {col}: Found {outliers} outliers (Bounds: {lower_bound:.2f} - {upper_bound:.2f})")
                # For this assignment, we will filter them out to demonstrate rigorous cleaning
                initial_count = len(self.df_cleaned)
                self.df_cleaned = self.df_cleaned[(self.df_cleaned[col] >= lower_bound) & (self.df_cleaned[col] <= upper_bound)]
                removed = initial_count - len(self.df_cleaned)
                total_outliers_removed += removed
        
        self.stats_log['outliers_removed'] = total_outliers_removed
        self.stats_log['final_rows'] = len(self.df_cleaned)

    def generate_data_dictionary(self):
        """4. Data Dictionary Generation."""
        print("\n--- 4. Data Dictionary ---")
        data_dict = []
        for col in self.df.columns:
            data_dict.append({
                'Field': col,
                'Type': str(self.df[col].dtype),
                'Description': 'Calculated/Recorded metrics', # Placeholder for automated desc
                'Example Value': self.df[col].iloc[0]
            })
        self.dd_df = pd.DataFrame(data_dict)
        return self.dd_df

    def validation_report(self):
        """3. Validation: Reconciliation Note."""
        print("\n--- 3. Validation & Reconciliation Report ---")
        report = pd.DataFrame({
            'Metric': ['Total Rows', 'Duplicates', 'Missing Values', 'Outliers Removed'],
            'Before': [self.stats_log['initial_rows'], self.stats_log['duplicates'], self.stats_log['initial_missing'], 0],
            'After': [self.stats_log['final_rows'], 0, 0, self.stats_log['outliers_removed']],
            'Note': [
                f"Retained { (self.stats_log['final_rows']/self.stats_log['initial_rows'])*100:.1f}%",
                "Removed all duplicates",
                "Imputed/Removed",
                "Filtered via IQR (1.5x)"
            ]
        })
        print(report.to_string(index=False))
        return report

# Execution
if __name__ == "__main__":
    pipeline = DataCleaner(r'd:\ai-skill\5_heart_2020.csv')
    pipeline.load_data()
    pipeline.audit_data()
    pipeline.clean_data()
    
    # Generate Outputs
    print("\n[OUTPUT: Data Dictionary]")
    dd = pipeline.generate_data_dictionary()
    print(dd.to_string(index=False))
    
    # Final Validation
    pipeline.validation_report()
