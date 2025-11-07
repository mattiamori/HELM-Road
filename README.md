# Secure Federated Road Sign Damage Classification Using Partial Homomorphic Encryption

**Authors:** Stefano Cirillo, Mattia Mori, Giuseppe Polese, Nicola Pio Santorsa, Giandomenico Solimando

**Architecture Image:**
![HELM-ROAD Architecture](architecture.png)

---

## Abstract

The integration of artificial intelligence and Internet of Things (IoT) technologies is rapidly transforming contemporary urban environments into Smart Cities. These advances aim to enhance citizens' quality of life and optimize public services such as intelligent transportation, traffic control, and public safety. In this scenario, road signs play a critical role in regulating urban mobility, and their maintenance can lead to difficult driving conditions, traffic inefficiencies, and increased economic costs. To address these challenges, this work introduces a privacy-preserving architecture for automated road sign monitoring and predictive maintenance based on Federated Learning (FL). The proposed system enables decentralized detection of damaged signs directly on edge devices, such as roadside cameras, ensuring that sensitive visual data never leaves local environments. Furthermore, we integrate Partially Homomorphic Encryption (PHE) to secure the communication of model updates, preventing information leakage during aggregation. We validate our approach through extensive experimentation on multiple lightweight neural networks deployed in realistic federated scenarios.

---

## What the Code Does

This project implements a federated learning system for classifying road sign damage in a privacy-preserving manner. The architecture consists of the following key components:

- **Federated Server (`federated_server.py`):** Orchestrates the federated learning process. It manages client connections, initiates training rounds, aggregates model updates, and evaluates the global model. It serves a dashboard to monitor training progress.
- **Federated Client (`federated_client.py`):** Simulates an edge device. It manages a local model, communicates with the server, performs local training on its data partition, and handles the encryption of model weights before sending them to the server.
- **Aggregator (`aggregator.py`):** A server-side module responsible for aggregating weights from multiple clients. It supports various aggregation algorithms like FedAvg, FedProx, and FedLC, and can handle both plaintext and homomorphically encrypted model updates.
- **Trusted Authority (`trusted_authority.py`):** A separate server responsible for generating and securely distributing Paillier cryptographic key pairs to clients. This ensures that the main federated server remains key-agnostic and enhances security.
- **Grid Search (`federated_grid_search.py`):** A powerful script to automate the process of running multiple federated learning experiments with different hyperparameter combinations in parallel. It systematically explores the search space defined in `grid_search_config.json` to find the best-performing configurations.
- **Data Splitter (`data_splitter.py`):** A utility to split the main dataset into multiple client-specific subsets for simulating a federated environment. It uses stratified splitting to maintain the class distribution across all clients.
- **Model (`convolutional_net.py`):** Defines the deep learning model architecture. It uses a pre-trained model (e.g., ResNet18) with a custom, trainable classification head. It also includes the logic for local training and validation.
- **Encryption (`utils.py`, `keygen.py`):** Provides utility functions for object serialization, homomorphic encryption and decryption of model weights using the Paillier cryptosystem.

The system workflow is as follows:

1.  The `federated_grid_search.py` script reads the hyperparameter combinations from `cfg/grid_search_config.json`.
2.  For each experiment, it starts a **Trusted Authority** server to manage cryptographic keys and a **Federated Server**.
3.  It then launches multiple **Federated Clients** in parallel.
4.  Each client connects to the server and retrieves cryptographic keys from the Trusted Authority.
5.  The server orchestrates training rounds, sending the global model to a selection of clients.
6.  Clients train the model on their local data, encrypt the updated weights, and send them back to the server.
7.  The server's **Aggregator** homomorphically sums the encrypted updates to produce a new global model, without ever seeing the plaintext weights.
8.  This process repeats for a defined number of global rounds, and the results of each experiment are saved to `csv/training_parameters.csv`.

---

## Models Tested

### Benchmarking with PFLlib

An extensive grid search was conducted to identify the optimal model for the road sign classification task using the PFLLib framework (`https://github.com/TsingZ0/PFLlib`). The following models were evaluated:

- **ResNet** (variants 18, 34, and 50)
- **ResNeXt-50**
- **GoogLeNet**
- **MobileNetV2**

The following hyperparameters were explored using a grid search on the framework:

- **`device`**: ["cuda"]
- **`model_name`**: ["ResNet18"]
- **`global_epoch`**: [5, 10, 20, 30, 50]
- **`local_epoch`**: [1, 2, 3, 5, 10]
- **`num_clients`**: [4, 8, 10]
- **`models_percentage`**: [0.5, 1]
- **`learning_rate`**: [0.1, 0.01, 0.001]
- **`batch_size`**: [16]
- **`fedprox_mu`**: [0.05]
- **`aggregation_algorithm`**: ["FedLC", "FedProx", "FedAvg"]

### Model Adopted in this Approach

Based on the benchmarking results, **ResNet18** was selected as the backbone for the classification model. It offers a strong balance between performance and computational efficiency, making it suitable for deployment on resource-constrained edge devices.

A custom classification head is appended to the frozen ResNet18 backbone. The number of layers in this head is a tunable hyperparameter, allowing for flexibility in model complexity.

---

## Parameters Tested

The following hyperparameters were explored using the grid search functionality (`federated_grid_search.py`) as defined in `cfg/grid_search_config.json`:

- **`encryption_mode`**: ["direct_encrypted_update", "no_encryption"]
- **`device`**: ["cuda"]
- **`model_name`**: ["ResNet18"]
- **`global_epoch`**: [5, 10, 20, 30, 50]
- **`local_epoch`**: [1, 2, 3, 5, 10]
- **`num_clients`**: [4, 8, 10]
- **`models_percentage`**: [0.5, 1]
- **`learning_rate`**: [0.1, 0.01, 0.001]
- **`batch_size`**: [16]
- **`fedprox_mu`**: [0.05]
- **`num_custom_layers`**: [2, 4, 6, 8]
- **`aggregation_algorithm`**: ["FedLC", "FedProx", "FedAvg"]

---

## How to Run It

1.  **Install Dependencies:**
    Make sure you have Python 3.11 installed. Then, install the required libraries using pip:

    ```bash
    pip install -r requirements.txt
    ```

    (to install pytorch, use the guide available at https://pytorch.org/. We used CUDA 12.6.)

2.  **Dataset:**

    - The image dataset is in `dataset/Cropped_ROI/`.
    - The dataset should be organized into two subdirectories: `Damaged` and `healthy`.
    - Ensure you have the `roi_annotation.csv` file in the `dataset/` directory, which should contain at least 'filename' and 'class' columns.

3.  **Generate Cryptographic Keys (Optional):**
    If you need to regenerate the Paillier keys for the Trusted Authority, run the `keygen.py` script. This will create `pubkey.pkl` and `privkey.pkl` in a `keys/` directory. The current implementation generates keys on the fly within the Trusted Authority, so this step is not strictly necessary for running the simulation.

    ```bash
    python keygen.py
    ```

4.  **Configure the Grid Search:**
    Modify the `cfg/grid_search_config.json` file to define the hyperparameter space you want to explore. You can change learning rates, the number of epochs, the number of clients, and other parameters listed above.

5.  **Start the Federated Learning Grid Search:**
    Execute the main grid search script. This will start the server, the trusted authority, and the clients for each parameter combination, running multiple experiments in parallel.

    ```bash
    python federated_grid_search.py
    ```

6.  **Monitor and View Results:**
    - The progress of the experiments will be printed to the console.
    - Detailed logs for each component are saved in the `logs_run_*/` directories.
    - Final results and performance metrics for each completed run are aggregated in `csv/training_parameters.csv`.

## Data Usage Agreement/ How to cite

By using this dataset, you agree to cite the following article:

@inproceedings{cirillo2025secure,
title={Secure Federated Road Sign Damage Classification Using Partial Homomorphic Encryption},
author={Cirillo, S. and Mori, M. and Polese, G. and Santorsa, N. P. and Solimando, G.},
booktitle={TBD},
  year={2025}
}
