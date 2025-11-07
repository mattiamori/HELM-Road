import os
import pandas as pd
import shutil
from sklearn.model_selection import StratifiedKFold, train_test_split
from typing import List


class DatasetSplitter:
    """
    Splits an image dataset into multiple client-specific subsets for federated learning.

    This class reads a CSV annotation file, performs a stratified split to ensure
    class distribution is maintained across clients, and copies the corresponding
    image files into a directory structure suitable for training.
    """

    def __init__(self, output_base_dir: str, source_images_dir: str, num_clients: int):
        """
        Args:
            output_base_dir (str): The root directory where client data folders will be created.
            source_images_dir (str): The directory containing the source images and annotation file.
            num_clients (int): The number of clients to split the data for.
        """
        self.output_base_dir = output_base_dir
        self.source_images_dir = source_images_dir
        self.num_clients = num_clients

        os.makedirs(self.output_base_dir, exist_ok=True)

        annotations_path = os.path.join(self.source_images_dir, 'roi_annotation.csv')
        try:
            self.dataframe = pd.read_csv(annotations_path)
        except FileNotFoundError:
            print(f"Error: Annotation file not found at {annotations_path}")
            raise

    def _copy_images(self, indices: List[int], client_dir: str, split_name: str) -> None:
        """
        Copies image files to the appropriate train/validation directory for a client.

        Args:
            indices (List[int]): A list of dataframe indices for the images to copy.
            client_dir (str): The destination directory for the current client.
            split_name (str): The name of the split (e.g., 'train', 'valid').
        """
        for index in indices:
            row = self.dataframe.loc[index]
            filename = row['filename']
            # Assuming class 0 is 'damaged' and class 1 is 'healthy'
            class_name = "damaged" if row['class'] == 0 else "healthy"

            destination_dir = os.path.join(client_dir, split_name, class_name)
            os.makedirs(destination_dir, exist_ok=True)

            source_image_path = os.path.join(self.source_images_dir, class_name, filename)
            destination_image_path = os.path.join(destination_dir, filename)

            if os.path.exists(source_image_path):
                shutil.copy(source_image_path, destination_image_path)
            else:
                print(f"Warning: Source image not found and will be skipped: {source_image_path}")

    def _clear_existing_split(self) -> None:
        """
        Deletes all contents of the output directory to ensure a clean split.

        Warning: This is a destructive operation.
        """
        print(f"Clearing existing data in '{self.output_base_dir}'...")
        if os.path.exists(self.output_base_dir):
            for item_name in os.listdir(self.output_base_dir):
                item_path = os.path.join(self.output_base_dir, item_name)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    print(f"  - Deleted directory: {item_path}")
        print("Clearing complete.")

    def split_dataset(self, validation_split_size: float = 0.1) -> None:
        """
        Performs the main dataset splitting operation.

        It first clears any previous splits, then uses StratifiedKFold to divide
        the data among clients, and for each client's data, performs a further
        split into training and validation sets.

        Args:
            validation_split_size (float): The fraction of each client's data to
                                           be used for validation (e.g., 0.1 for 10%).
        """
        self._clear_existing_split()

        # Use StratifiedKFold to distribute data to clients, preserving class ratios
        skf = StratifiedKFold(n_splits=self.num_clients, shuffle=True, random_state=42)

        X = self.dataframe['filename']
        y = self.dataframe['class']

        for i, (_, client_indices) in enumerate(skf.split(X, y)):
            client_dir = os.path.join(self.output_base_dir, f"client_{i}")
            os.makedirs(client_dir, exist_ok=True)
            print(f"Processing data for client_{i}...")

            # Split this client's data into their own train and validation sets
            train_indices, valid_indices = train_test_split(
                client_indices,
                test_size=validation_split_size,
                random_state=42,
                stratify=y.iloc[client_indices]  # Stratify within the client's subset
            )

            self._copy_images(train_indices, client_dir, "train")
            self._copy_images(valid_indices, client_dir, "valid")
            print(f"  - Created train set with {len(train_indices)} samples.")
            print(f"  - Created valid set with {len(valid_indices)} samples.")