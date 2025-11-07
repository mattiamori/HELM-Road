import time
import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from typing import List, Dict, Tuple
import logging


from conv_models.convolutional_net import ConvolutionalNet
from utils import object_to_pickle_string, pickle_string_to_object, sum_encrypted_weights, \
    multiply_encrypted_weights_by_scalar

NUM_CLASSES = 2


class Aggregator:
    def __init__(self, config: Dict, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.current_weights = self._initialize_weights()
        self.metrics_history: Dict[int, Dict] = {}
        self.best_f1_score: float = 0.0
        self.best_accuracy: float = 0.0
        self.best_precision: float = 0.0
        self.best_recall: float = 0.0
        self.best_loss: float = float('inf')
        self.best_model_weights: List[np.ndarray] = None
        self.best_round: int = -1
        self.prev_test_loss: float = None
        self.early_stop_counter: int = 0
        self.training_start_time: float = time.time()

        # Aggiunto per mantenere il riepilogo
        self.run_summary: Dict = None

    def _initialize_weights(self) -> List[np.ndarray]:
        """
        Initializes the model weights by creating a temporary model instance.

        Returns:
            A list of NumPy arrays representing the initial trainable parameters.
        """
        self.logger.info("Initializing model weights...")
        temp_model = ConvolutionalNet(
            dataset_path="",  # No data needed for initialization
            model_name=self.config['model_name'],
            device=self.config['device'],
            num_custom_layers=self.config['num_custom_layers'],
        )
        initial_weights = temp_model.get_weights()
        self.logger.info("Trainable parameters initialized.")
        del temp_model
        return initial_weights

    # aggregator.py -> aggregate_weights (MODIFICATO)

    def aggregate_weights(self, client_updates: List[Dict], algorithm: str) -> bool:
        """
        Aggregates weights... Returns True on success, False if no updates were provided.
        """
        self.logger.info(f"Aggregating weights using '{algorithm}'...")

        if not client_updates:
            self.logger.warning("No client updates received for aggregation. Model weights will not be updated.")
            return False  # Segnala che l'aggregazione non è avvenuta

        client_weights = [u['weights'] for u in client_updates]
        client_sizes = [u['train_size'] for u in client_updates]

        if algorithm in ["FedAvg", "FedProx", "FedLC"]:
            self._federated_summation(client_weights, client_sizes)
            return True
        else:
            raise ValueError(f"Aggregation algorithm '{algorithm}' is not supported.")


    def _federated_summation(self, client_weights: List[List[np.ndarray]], client_sizes: List[int]):
        """Performs a weighted summation and returns the sum and total size."""
        total_size = sum(client_sizes)
        if not client_weights:
            self.logger.warning("No client weights to sum.")

        summed_weights = [w * client_sizes[0] for w in client_weights[0]]

        for client_idx in range(1, len(client_weights)):
            for i in range(len(summed_weights)):
                summed_weights[i] += client_weights[client_idx][i] * client_sizes[client_idx]

        self.logger.info(f"Successfully performed weighted summation. Total training size: {total_size}.")
        self.current_weights = summed_weights

    def aggregate_encrypted_updates(self, round_client_updates):
        """
        Aggregates homomorphically encrypted weights.

        This method performs a weighted SUM of encrypted updates.
        Weights are multiplied by their integer `train_size` and then summed.
        The final division happens on the client side after decryption.
        """

        client_updates = round_client_updates
        client_sizes = [update['train_size'] for update in client_updates]

        # Step 1: Multiply the first client's weights by its training size
        summed_encrypted_weights = multiply_encrypted_weights_by_scalar(
            client_updates[0]['weights'], client_sizes[0]
        )

        # Step 2: Add the other clients' weighted updates
        for i in range(1, len(client_updates)):
            weighted_update = multiply_encrypted_weights_by_scalar(
                client_updates[i]['weights'], client_sizes[i]
            )
            summed_encrypted_weights = sum_encrypted_weights(summed_encrypted_weights, weighted_update)

        # The result is the encrypted SUM, not the average.
        self.current_weights = summed_encrypted_weights
        self.logger.info("Encrypted aggregation (weighted sum) complete.")

    def aggregate_train_loss(self, client_losses: List[float], current_round: int) -> None:
        """Aggregates training loss using a simple average."""
        avg_loss = np.mean(client_losses)
        self.logger.info(f"Round {current_round} - Average training loss: {avg_loss:.4f}")
        if current_round not in self.metrics_history:
            self.metrics_history[current_round] = {}
        self.metrics_history[current_round]['train_loss'] = avg_loss

    def aggregate_train_loss_weighted(self, client_losses: List[float], client_sizes: List[int],
                                      current_round: int) -> None:
        """Aggregates training loss using a weighted average based on dataset size."""
        total_size = sum(client_sizes)
        if total_size == 0:
            self.aggregate_train_loss(client_losses, current_round)  # Fallback
            return

        weighted_loss = np.average(client_losses, weights=client_sizes)
        self.logger.info(f"Round {current_round} - Weighted average training loss: {weighted_loss:.4f}")
        if current_round not in self.metrics_history:
            self.metrics_history[current_round] = {}
        self.metrics_history[current_round]['train_loss'] = weighted_loss

    def aggregate_evaluation_results(self, eval_updates: List[Dict], current_round: int) -> bool:
        """
        Aggregates evaluation metrics from all clients and checks for the best model.

        Args:
            eval_updates (List[Dict]): A list of evaluation dictionaries from clients.
            current_round (int): The current training round number.

        Returns:
            bool: True if early stopping condition is met, False otherwise.
        """
        client_sizes = [u['test_size'] for u in eval_updates]

        # Aggregate metrics, weighted by test set size
        avg_test_loss = np.average([u['test_loss'] for u in eval_updates], weights=client_sizes)
        avg_test_f1 = np.average([u['test_f1'] for u in eval_updates], weights=client_sizes)
        avg_test_acc = np.average([u['test_acc'] for u in eval_updates], weights=client_sizes)
        avg_test_prec = np.average([u['test_prec'] for u in eval_updates], weights=client_sizes)
        avg_test_recall = np.average([u['test_recall'] for u in eval_updates], weights=client_sizes)

        # Log and store metrics
        self.logger.info("--- Round %d Evaluation Summary ---", current_round)
        self.logger.info("Average Test Loss: %.4f", avg_test_loss)
        self.logger.info("Average F1 Score: %.4f", avg_test_f1)
        self.logger.info("Average Accuracy: %.4f", avg_test_acc)
        self.logger.info("----------------------------------")

        self.metrics_history[current_round].update({
            'test_loss': avg_test_loss,
            'test_f1': avg_test_f1,
            'test_acc': avg_test_acc,
            'test_prec': avg_test_prec,
            'test_recall': avg_test_recall,
            'timestamp': time.time() - self.training_start_time
        })

        # Check for new best model
        if avg_test_f1 > self.best_f1_score:
            self.logger.info("Nuovo miglior modello trovato nel round %d con F1-Score: %.4f", current_round,
                             avg_test_f1)
            self.best_f1_score = avg_test_f1
            self.best_loss = avg_test_loss
            # Salva i pesi del modello solo quando l'F1-score migliora
            self.best_model_weights = self.current_weights
            self.best_round = current_round

        if avg_test_acc > self.best_accuracy:
            self.best_accuracy = avg_test_acc

        if avg_test_prec > self.best_precision:
            self.best_precision = avg_test_prec

        if avg_test_recall > self.best_recall:
            self.best_recall = avg_test_recall

        # --- FINE DELLA CORREZIONE ---

        # La logica di early stopping rimane invariata
        if self.prev_test_loss is not None and avg_test_loss > self.prev_test_loss:
            self.early_stop_counter += 1
            self.logger.warning("Test loss increased. Early stopping counter: %d/%d",
                                self.early_stop_counter, self.config['early_stop_patience'])
        else:
            self.prev_test_loss = avg_test_loss
            self.early_stop_counter = 0  # Reset if loss improves or stays same



        if self.early_stop_counter >= self.config['early_stop_patience']:
            return True  # Signal to stop

        return False

    def log_best_model_stats(self):
        """Logs a summary of the best performing model at the end of training."""
        self.logger.info("=" * 30)
        self.logger.info("Federated Training Finished")
        self.logger.info("Best model found at round: %d", self.best_round)
        self.logger.info("Best Test Loss: %.4f", self.best_loss)
        self.logger.info("Best F1 Score: %.4f", self.best_f1_score)
        self.logger.info("Best Accuracy: %.4f", self.best_accuracy)
        self.logger.info("Best Precision: %.4f", self.best_precision)
        self.logger.info("Best Recall: %.4f", self.best_recall)
        self.logger.info("=" * 30)

    def get_stats(self) -> pd.DataFrame:
        """Returns the training history as a pandas DataFrame."""
        if not self.metrics_history:
            return pd.DataFrame(columns=['train_loss', 'test_loss', 'test_f1', 'test_acc'])
        return pd.DataFrame.from_dict(self.metrics_history, orient='index')

    def save_results(self) -> None:
        """
        Saves run-specific results (metrics CSV) and prepares the summary dictionary.
        """
        # Il percorso di output ora è specifico del worker, gestito in federated_grid_search
        output_dir = self.config['csv_output_path']

        metrics_path = os.path.join(output_dir, "trainings")
        os.makedirs(metrics_path, exist_ok=True)

        timestr = time.strftime('%Y%m%d-%H%M%S')
        metrics_df = self.get_stats()

        # Salva il file di metriche specifico per questa esecuzione
        worker_id = self.config.get('worker_id', 'NA')
        metrics_filename = os.path.join(metrics_path, f"{timestr}_worker_{worker_id}_metrics.csv")
        metrics_df.to_csv(metrics_filename)
        self.logger.info("Saved training metrics to %s", metrics_filename)

        # Prepara il dizionario di riepilogo ma NON lo scrive qui
        self.run_summary = {
            'model_name': self.config['model_name'],
            'device': self.config['device'],
            'global_epoch': self.config['global_epoch'],
            'models_percentage': self.config['models_percentage'],
            'local_epoch': self.config['local_epoch'],
            'num_clients': self.config['num_clients'],
            'learning_rate': self.config['learning_rate'],
            'batch_size': self.config['batch_size'],
            'aggregation_algorithm': self.config['aggregation_algorithm'],
            'encryption_mode': self.config['encryption_mode'],
            'fedprox_mu': self.config.get('fedprox_mu', 0.0),
            'best_round': self.best_round,
            'best_f1': self.best_f1_score,
            'best_acc': self.best_accuracy,
            'best_prec': self.best_precision,
            'best_recall': self.best_recall,
            'best_loss': self.best_loss,
            'total_duration': time.time() - self.training_start_time,
            'dataframe_path': metrics_filename,
            'num_custom_layers': self.config['num_custom_layers'],
        }
        self.logger.info("Run summary has been prepared.")

    def get_run_summary(self) -> Dict:
        """
        Returns the summary dictionary of the completed run.
        """
        return self.run_summary

    def get_parameter_plots(self) -> List[str]:
        """Generates and saves plots of loss and metrics over rounds."""
        df = self.get_stats()
        if df.empty:
            return []

        plots_dir = self.config.get('plot_dir', "static/Image")
        os.makedirs(plots_dir, exist_ok=True)

        plot_paths = []
        timestr = time.strftime('%Y%m%d-%H%M%S')

        # Loss Plot
        plt.figure()
        plt.title("Train and Test Loss vs. Rounds")
        plt.plot(df.index, df['train_loss'], label="Train Loss")
        plt.plot(df.index, df['test_loss'], label="Test Loss")
        plt.xlabel("Round")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        path = os.path.join(plots_dir, f"{timestr}_Loss.png")
        plt.savefig(path)
        plt.close()
        plot_paths.append(path)

        # Metrics Plot
        plt.figure()
        plt.title("Test Metrics vs. Rounds")
        plt.plot(df.index, df['test_f1'], label="F1 Score")
        plt.plot(df.index, df['test_acc'], label="Accuracy")
        plt.plot(df.index, df['test_prec'], label="Precision")
        plt.plot(df.index, df['test_recall'], label="Recall")
        plt.xlabel("Round")
        plt.ylabel("Score")
        plt.legend(loc="lower right")
        path = os.path.join(plots_dir, f"{timestr}_Metrics.png")
        plt.savefig(path)
        plt.close()
        plot_paths.append(path)

        return plot_paths