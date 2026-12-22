# Databricks notebook source
from runtime.nutterfixture import NutterFixture, tag
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

env = os.environ.get("ENVIRONMENT")

# establish the label encoding function
def label_encode(df, column, drop_old):
    encoder = LabelEncoder()
    df[column + '_encoded'] = encoder.fit_transform(df[column])
    df = df.drop(columns=[column]) if drop_old else df
    return df

class MLOpsTests(NutterFixture):
    def __init__(self):
        super().__init__()  # Call the parent class constructor
        self.actual_row_count = 0
        self.columns = None
        self.label_encoding = None

    def run_test_row_count_in_table(self):
        # This is the 'run' part where you perform your operations
        # Query the Spark table and get the row count
        self.actual_row_count = spark.table(f"{env}_music.default.spotify_tracks_dataset").count()

    def assertion_test_row_count_in_table(self):
        # This is the 'assertion' part where you check the conditions
        assert (
            self.actual_row_count == 114000
        ), f"Expected 0 rows, found {self.actual_row_count}"
    
    def run_test_columns(self):
        # This is the 'run' part where you perform your operations
        # Query the Spark table and get the row count
        self.columns = spark.table(f"{env}_music.default.spotify_tracks_dataset").columns
    
    def assertion_test_columns(self):
        # This is the 'assertion' part where you check the conditions
        assert (
            self.columns == ['track_id','artists','album_name','track_name','popularity','duration_ms','explicit','danceability','energy','key','loudness','mode','speechiness','acousticness','instrumentalness','liveness','valence','tempo','time_signature','track_genre']
        ), f"Did not find the expecte columns, found {self.columns}"

    def run_test_label_encoding(self):
        # This is the 'run' part where you perform your operations
        # Query the Spark table and get the row count
        data = {
            'track_genre': ['pop', 'rock','country']
        }
        df = pd.DataFrame(data)
        encoded_df = label_encode(df, 'track_genre', drop_old=True)
        self.label_encoding = encoded_df.track_genre_encoded.values.tolist()
    
    def assertion_test_label_encoding(self):
        # This is the 'assertion' part where you check the conditions
        assert (
            self.label_encoding == [1,2,0]
        ), f"Did not find the expecte columns, found {self.columns}"


# Create an instance of your test class
test = MLOpsTests()

# Execute the tests
result = test.execute_tests()

# Print the test results
print(result.to_string())

result.exit(dbutils)
