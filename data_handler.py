"""
Data handling for tweet datasets
"""
import csv
import json
import pandas as pd
import os


class TwitterDataHandler:
    """Handle loading and saving tweet data"""

    @staticmethod
    def load_csv(filepath):
        """Load tweets from CSV file"""
        try:
            df = pd.read_csv(filepath)
            return df
        except FileNotFoundError:
            print(f"Error: File '{filepath}' not found")
            return None
        except Exception as e:
            print(f"Error loading CSV: {e}")
            return None

    @staticmethod
    def load_json(filepath):
        """Load tweets from JSON file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return pd.DataFrame(data)
        except FileNotFoundError:
            print(f"Error: File '{filepath}' not found")
            return None
        except Exception as e:
            print(f"Error loading JSON: {e}")
            return None

    @staticmethod
    def load_from_list(tweets):
        """Load tweets from a Python list"""
        if isinstance(tweets, list):
            return pd.DataFrame({'tweet': tweets})
        return None

    @staticmethod
    def save_results(results_df, output_path, format='csv'):
        """Save analysis results to file"""
        try:
            if format == 'csv':
                results_df.to_csv(output_path, index=False, encoding='utf-8')
                print(f"Results saved to {output_path}")
            elif format == 'json':
                results_df.to_json(output_path, orient='records', indent=2, force_ascii=False)
                print(f"Results saved to {output_path}")
            elif format == 'excel':
                results_df.to_excel(output_path, index=False)
                print(f"Results saved to {output_path}")
        except Exception as e:
            print(f"Error saving results: {e}")

    @staticmethod
    def get_tweet_column(df):
        """Auto-detect tweet text column in dataframe"""
        possible_names = ['tweet', 'text', 'content', 'message', 'tweet_text']
        for col in possible_names:
            if col in df.columns:
                return col
        # If not found, return first column
        return df.columns[0] if len(df.columns) > 0 else None
