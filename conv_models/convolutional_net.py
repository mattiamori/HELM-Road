import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import os
import time
import copy
import numpy as np
from typing import Tuple, Dict, List, Any

# Define constants for clarity
NUM_CLASSES = 2


class ConvolutionalNet:
    """
    Manages a convolutional neural network model for training and evaluation.

    This class handles model loading (e.g., ResNet18), data transformation,
    training with various federated learning algorithms (FedAvg, FedProx, FedLC),
    validation, and weight management.
    """

    def __init__(self, dataset_path: str, model_name: str = 'ResNet18', device: str = 'cuda', num_custom_layers: int = 2):
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.num_custom_layers = num_custom_layers
        self.device = self._get_device(device)
        self.model = self._initialize_model().to(self.device)
        self.criterion = nn.CrossEntropyLoss()


        # Standard transformation pipeline for ImageNet-based models
        self.transform_pipeline = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.calibration_term = torch.zeros(NUM_CLASSES, device=self.device)

    # NUOVO METODO: Per ottenere il conteggio dei campioni per classe
    def get_samples_per_class(self) -> np.ndarray:
        """Calculates and returns the number of samples for each class."""
        samples = torch.zeros(NUM_CLASSES, device=self.device)
        try:
            train_loader = self._get_dataloader('train', batch_size=32)
            for _, labels in train_loader:
                for label in labels:
                    samples[label.item()] += 1
        except FileNotFoundError:
            print("Warning: Training data not found during sample count.")
        return samples.cpu().numpy()

    def set_calibration_term(self, calibration_val: np.ndarray):
        """Receives the 1D calibration value and sets it for the model."""
        # Salva il termine di calibrazione come un semplice vettore 1D
        self.calibration_term = torch.from_numpy(calibration_val).float().to(self.device)
        print("Static 1D calibration term has been set for the model.")

    def _get_device(self, device_str: str) -> torch.device:
        """Determines the torch device to use."""
        if device_str == 'cuda' and torch.cuda.is_available():
            print("CUDA is available. Using GPU.")
            return torch.device("cuda:0")
        print("Using CPU.")
        return torch.device("cpu")

    def _initialize_model(self) -> nn.Module:
        """
        Loads a pre-trained model, freezes its layers, and adds a new trainable classifier.
        """
        print(f"Loading pre-trained {self.model_name} model...")
        if self.model_name == 'ResNet18':
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_features = model.fc.in_features
        elif self.model_name == 'ResNet50':
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            num_features = model.fc.in_features
        # Add other models here if needed
        else:
            raise ValueError(f"Model '{self.model_name}' is not supported.")

        # Freeze all layers of the pre-trained model
        for param in model.parameters():
            param.requires_grad = False

        # Replace the final fully connected layer with a new trainable classifier
        print(f"Creating a new trainable classifier with {num_features} input features.")
        # Inizio della logica dinamica
        layers = []
        num_layers = self.num_custom_layers

        # Gestione del caso in cui non ci siano abbastanza layer per la logica di dimezzamento
        if num_layers < 2:
            # Se c'è un solo layer, collega direttamente input e output
            layers.append(nn.Linear(num_features, NUM_CLASSES))
        else:
            # 1. Primo layer: da num_features a 256
            in_size = num_features
            out_size = 256
            layers.extend([
                nn.Linear(in_size, out_size),
                nn.ReLU(),
                nn.Dropout(0.4)
            ])

            # 2. Layer intermedi: dimezzano le feature a ogni passo
            # Questo ciclo viene eseguito per tutti i layer tranne il primo e l'ultimo
            in_size = out_size
            for _ in range(num_layers - 2):
                out_size = in_size // 2
                layers.extend([
                    nn.Linear(in_size, out_size),
                    nn.ReLU(),
                    nn.Dropout(0.4)
                ])
                in_size = out_size

            layers.append(nn.Linear(in_size, NUM_CLASSES))
        model.fc = nn.Sequential(*layers)
        return model

    def _get_dataloader(self, split: str, batch_size: int) -> DataLoader:
        """Creates a DataLoader for a specific dataset split (train or valid)."""
        data_path = os.path.join(self.dataset_path, split)
        if not os.path.isdir(data_path):
            raise FileNotFoundError(f"Dataset directory not found for split '{split}': {data_path}")

        dataset = ImageFolder(root=data_path, transform=self.transform_pipeline)
        return DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'))

    def train(self, epochs: int, lr: float, batch_size: int,
              algorithm: str = "FedAvg", global_weights: List[np.ndarray] = None,
              mu: float = 0.0) -> Tuple[float, Dict, float, int]:

        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        optimizer = torch.optim.Adam(trainable_params, lr=lr)
        train_loader = self._get_dataloader('train', batch_size)

        print(f"Starting local training with algorithm: {algorithm}...")

        global_params_tensor = None
        if algorithm == 'FedProx' and global_weights is not None:
            # Keep global parameters on device for proximity term calculation
            global_params_tensor = [torch.from_numpy(w).to(self.device) for w in global_weights]

        total_training_time = 0.0
        training_metrics = {'f1_score': [], 'accuracy': [], 'precision': [], 'recall': []}
        final_train_loss = 0.0

        for epoch in range(epochs):
            start_time = time.time()

            epoch_loss = self._run_training_epoch(
                train_loader, optimizer, algorithm, global_params_tensor, mu
            )

            valid_loss, metric_score, valid_time, _ = self.validate(batch_size)

            # Store metrics
            for key, value in metric_score.items():
                training_metrics[key].append(value)

            epoch_duration = time.time() - start_time
            total_training_time += epoch_duration
            final_train_loss = epoch_loss

            print(f"--- Epoch {epoch + 1}/{epochs} ---")
            print(f"Train Loss: {epoch_loss:.4f} | Valid Loss: {valid_loss:.4f}")
            print(f"Valid F1: {metric_score['f1_score']:.4f} | Valid Acc: {metric_score['accuracy']:.4f}")
            print(f"Epoch Duration: {epoch_duration:.2f}s")

        return total_training_time, training_metrics, final_train_loss, len(train_loader.dataset)

    def _run_training_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer,
                            algorithm: str, global_params: List[torch.Tensor], mu: float) -> float:
        """Runs a single epoch of training."""
        self.model.train()
        running_loss = 0.0

        for inputs, labels in loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            optimizer.zero_grad()

            outputs = self.model(inputs)

            if algorithm == 'FedLC':
                loss = self.criterion(outputs - self.calibration_term, labels)
            else:  # Per FedAvg e FedProx
                loss = self.criterion(outputs, labels)

            # Logica per FedProx (rimane invariata)
            if algorithm == 'FedProx' and mu > 0 and global_params:
                prox_term = 0.0
                local_params = filter(lambda p: p.requires_grad, self.model.parameters())
                for local_w, global_w in zip(local_params, global_params):
                    prox_term += (local_w - global_w).norm(2)
                loss += (mu / 2) * prox_term

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        return running_loss / len(loader.dataset)

    def validate(self, batch_size: int) -> Tuple[float, Dict, float, int]:
        """Evaluates the model on the validation set."""
        try:
            valid_loader = self._get_dataloader('valid', batch_size)
        except FileNotFoundError:
            return 0.0, {'f1_score': 0, 'accuracy': 0, 'precision': 0, 'recall': 0}, 0.0, 0

        self.model.eval()
        start_time = time.time()

        all_preds, all_labels = [], []
        running_loss = 0.0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)

                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = running_loss / len(valid_loader.dataset)
        duration = time.time() - start_time
        metrics = {
            'f1_score': f1_score(all_labels, all_preds, zero_division=0),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0)
        }

        return val_loss, metrics, duration, len(valid_loader.dataset)

    def get_weights(self) -> List[np.ndarray]:
        """Returns the weights of the trainable layers as a list of NumPy arrays."""
        return [param.data.cpu().numpy() for param in self.model.fc.parameters()]

    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Sets the weights of the trainable layers from a list of NumPy arrays."""
        for i, param in enumerate(self.model.fc.parameters()):
            param_tensor = torch.from_numpy(weights[i])
            param.data.copy_(param_tensor)