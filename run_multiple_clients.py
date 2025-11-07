import os
import time
import threading
import json
from typing import Dict, List

from data_splitter import DatasetSplitter
from federated_client import FederatedClient

# Define default paths
IMAGES_PATH = 'dataset/Cropped_ROI'
CLIENTS_DATA_DIR = "dataset/Clients"


def load_json(filename: str) -> Dict:
    """Loads a JSON file."""
    with open(filename) as f:
        return json.load(f)


def start_client_thread(config: Dict, dataset_path: str) -> None:
    """
    Initializes and runs a FederatedClient in a separate thread.

    Args:
        config (Dict): The configuration dictionary for the client.
        dataset_path (str): The path to the client's specific dataset.
    """
    print(f"Starting client for dataset: {dataset_path}")
    try:
        FederatedClient(config, dataset_path)
    except Exception as e:
        print(f"Error starting client for {dataset_path}: {e}")


def main(config: Dict, splitting_dir: str = CLIENTS_DATA_DIR) -> None:
    """
    Main function to split the dataset and launch multiple client simulations.

    Args:
        config (Dict): The main configuration dictionary, containing settings
                       like the number of clients.
        splitting_dir (str): The root directory where client datasets will be created.
    """
    num_clients = config['num_clients']

    # Split the dataset for the specified number of clients
    print("Preparing to split the dataset for", num_clients, "clients.")
    splitter = DatasetSplitter(
        output_base_dir=splitting_dir,
        source_images_dir=IMAGES_PATH,
        num_clients=num_clients
    )
    splitter.split_dataset()
    print("Dataset splitting complete.")

    threads: List[threading.Thread] = []
    for i in range(num_clients):
        client_dataset_path = os.path.join(splitting_dir, f'client_{i}')
        thread = threading.Thread(
            target=start_client_thread,
            args=(config, client_dataset_path)
        )
        thread.start()
        threads.append(thread)
        # Stagger client startups to avoid a thundering herd problem on the server
        time.sleep(2)

    # Wait for all client threads to complete
    for thread in threads:
        thread.join()

    print("All client threads have finished.")


if __name__ == '__main__':
    # This part would typically be called by the grid search script.
    # For standalone execution, you would need a sample config.
    print("This script is intended to be run by 'federated_grid_search.py'.")