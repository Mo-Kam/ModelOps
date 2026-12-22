# Databricks notebook source
from runtime.nutterfixture import NutterFixture, tag
from databricks.sdk import WorkspaceClient
import mlflow.deployments
import time

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("endpoint", "spotify-xgb-endpoint")
env = dbutils.widgets.get('env')
endpoint = dbutils.widgets.get('endpoint')

workspace_client = WorkspaceClient()
model_does_not_exist = True
retries = 0
max_retries = 40

while model_does_not_exist and retries < max_retries:

    #attempt to see if the model is in a stable state before moving on
    try:
        endpoint_status = workspace_client.serving_endpoints.get(name=endpoint)
        if endpoint_status.state.config_update.value == 'NOT_UPDATING' and endpoint_status.state.ready.value == 'READY':
            model_does_not_exist = False
            print(f"The model is deployed & ready to be smoke tested with the {endpoint} in {env}")
    except:
        # Sleep for where the model is likely still training
        print(f"Waiting for the model to be deployed to the {endpoint} in {env}...")
        time.sleep(60)

    # Sleep for where the model is liklely just updating versions
    print(f"Waiting for the model to be updated to the {endpoint} in {env}...")
    time.sleep(60)
    retries += 1

if model_does_not_exist:
    raise TimeoutError(f"Model deployment to {endpoint} in {env} did not complete after {max_retries} retries.")

class MLOpsTests(NutterFixture):
    def __init__(self):
        super().__init__()  # Call the parent class constructor
        self.model_response = None

    def run_test_ping_model(self):
        # This is the 'run' part where you perform your operations
        client = mlflow.deployments.get_deploy_client("databricks")

        # Prepare a sample input
        sample_input = [{'duration_ms': 440247,
          'explicit': 0,
          'danceability': 0.369,
          'energy': 0.598,
          'key': 7,
          'loudness': -6.984,
          'mode': 1,
          'speechiness': 0.0304,
          'acousticness': 0.00511,
          'instrumentalness': 0.0,
          'liveness': 0.176,
          'valence': 0.0466,
          'tempo': 148.014,
          'time_signature': 4,
          'track_genre_encoded': 113,
          'artists_encoded': 11740}]

        # Predict using the endpoint
        response = client.predict(
            endpoint="spotify-xgb-endpoint",
            inputs={
                "dataframe_records": sample_input
            }
        )

        self.model_response = response.get('predictions')[0]

    def assertion_test_ping_model(self):
        # Expecting the model response to now be a numeric value type vs none and above 0
        assert (
            self.model_response >= 0
        ), f"Expected a numeric value, found {self.model_response}"


# Create an instance of your test class
test = MLOpsTests()

# Execute the tests
result = test.execute_tests()

# Print the test results
print(result.to_string())

result.exit(dbutils)
