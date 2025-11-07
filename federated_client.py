import logging
import time
import os
import socketio
import json
import pickle
import numpy as np
from typing import Dict, Any
import threading
from conv_models.convolutional_net import ConvolutionalNet
from utils import object_to_pickle_string, pickle_string_to_object, encrypt_weights, decrypt_weights


class ContextFilter(logging.Filter):
    """A logging filter to add client_id context to log records."""

    def __init__(self, client_id: str):
        super().__init__()
        self.client_id = client_id

    def filter(self, record: logging.LogRecord) -> bool:
        record.client_id = self.client_id
        return True


def load_json(filename: str) -> Dict:
    """Loads a JSON file."""
    with open(filename) as f:
        return json.load(f)


class FederatedClient:
    """
    Implements the client-side logic for federated learning.

    This class manages the client's local model, communicates with the federated
    server via SocketIO, performs local training, and handles encryption of
    model weights.
    """

    def __init__(self, config: Dict, dataset_path: str):
        self.local_model: ConvolutionalNet = None
        self.config: Dict = config
        self.dataset_path: str = dataset_path
        self.client_id: str = os.path.basename(dataset_path)

        self.logger: logging.LoggerAdapter = self._setup_logger()

        # Le chiavi non vengono più caricate da file
        self.encryption_mode: str = self.config.get('encryption_mode', 'none')
        if self.encryption_mode != 'no_encryption':
            self.logger.info(
                "Encryption enabled. Keys will be requested from the Trusted Authority.")
            self.paillier_pubkey = None
            self.paillier_privkey = None
            # Evento per sincronizzare la ricezione delle chiavi
            self.keys_received_event = threading.Event()

        # Connessione al server principale
        self.sio = socketio.Client(
            logger=True, request_timeout=10, reconnection=True)
        self._register_event_handlers()
        self.connect_to_server()

    def _setup_logger(self) -> logging.LoggerAdapter:
        """Configures and returns a logger for the client."""
        # Creiamo un nome logger unico per evitare conflitti tra client di worker diversi
        worker_id = self.config.get('worker_id', 'N/A')
        logger_name = f"FederatedClient-W{worker_id}"
        base_logger = logging.getLogger(logger_name)

        if not base_logger.hasHandlers():
            datestr = time.strftime('%d%m')
            timestr = time.strftime('%m%d%H%M')

            log_dir_base = self.config.get('log_dir', 'logs')  # Fallback
            log_dir = os.path.join(log_dir_base, datestr, "FL-Client-LOG")
            os.makedirs(log_dir, exist_ok=True)

            file_handler = logging.FileHandler(os.path.join(
                log_dir, f'{timestr}_{self.client_id}.log'))
            file_handler.setLevel(logging.INFO)

            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.WARN)

            formatter = logging.Formatter(
                '%(asctime)s - %(client_id)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)
            stream_handler.setFormatter(formatter)

            base_logger.setLevel(logging.INFO)
            base_logger.addHandler(file_handler)
            base_logger.addHandler(stream_handler)

        adapter = logging.LoggerAdapter(
            base_logger, {'client_id': self.client_id})
        log_filter = ContextFilter(self.client_id)

        if not any(isinstance(f, ContextFilter) for f in adapter.logger.filters):
            adapter.logger.addFilter(log_filter)
        return adapter

    def _process_server_weights(self, data: Dict):
        """
        Processes weights from the server: decrypts if needed, then averages.
        Returns the final averaged weights, or None on failure.
        """
        weights_sum_pickled = data['current_weights']
        total_size = data.get('total_training_size', 0)
        weights_sum = pickle_string_to_object(weights_sum_pickled)

        plaintext_sum = None
        # round_number check for safety
        if self.encryption_mode != 'no_encryption' and data.get('round_number', 1) > 0:
            try:
                plaintext_sum = decrypt_weights(
                    self.paillier_privkey, weights_sum, logger=self.logger)
            except Exception as e:
                self.logger.error(
                    "Error during weight decryption: %s", e, exc_info=True)
                return None
        else:
            plaintext_sum = weights_sum

        if total_size > 0:
            return [w / total_size for w in plaintext_sum]
        else:
            self.logger.warning(
                "Total training size is 0. Using summed weights.")
            return plaintext_sum

    def connect_to_server(self) -> None:
        """Connects to the federated server and starts the event loop."""
        server_address = "http://" + \
            self.config['ip_address'] + ":" + str(self.config['port'])
        self.logger.info("Connecting to server at %s", server_address)
        try:
            self.sio.connect(server_address, transports=['websocket'])
            self.logger.info("Sending wake up message to the server.")
            self.sio.emit('client_wake_up')
            self.sio.wait()
        except socketio.exceptions.ConnectionError as e:
            self.logger.error("Failed to connect to the server: %s", e)
            exit(1)

    def _register_event_handlers(self) -> None:
        """Registers all SocketIO event handlers."""
        self.sio.on('connect', self._on_connect)
        self.sio.on('disconnect', self._on_disconnect)
        self.sio.on('reconnect', self._on_reconnect)
        self.sio.on('shutdown', self._on_shutdown)
        self.sio.on('init', self._on_init)
        self.sio.on('request_update', self._on_request_update)
        self.sio.on('stop_and_eval', self._on_stop_and_eval)
        self.sio.on('distribute_calibration', self._on_distribute_calibration)

    def _on_connect(self):
        self.logger.info(
            "Successfully connected to the server with SID: %s", self.sio.sid)

    def _on_disconnect(self):
        self.logger.info("Disconnected from the server.")
        self.sio.disconnect()

    def _on_reconnect(self):
        self.logger.info("Reconnected to the server.")

    def _on_shutdown(self):
        self.logger.info("Received shutdown signal from the server.")
        self.sio.disconnect()

    def _on_init(self, data: Dict):
        """Handles initialization signal and retrieves keys from the TA."""
        self.logger.info("Received initialization signal from server.")

        if self.encryption_mode != 'no_encryption':
            ta_address = data['ta_address']
            self.logger.info(
                "Connecting to Trusted Authority at %s to retrieve keys.", ta_address)

            # Creiamo un client SocketIO separato per comunicare con la TA
            ta_sio = socketio.Client(reconnection=False)

            @ta_sio.on('distribute_keys')
            def on_receive_keys(key_data):
                """Callback for when keys are received from the TA."""
                self.logger.info("Keys received from Trusted Authority.")
                self.paillier_pubkey = pickle_string_to_object(
                    key_data['pubkey'])
                self.paillier_privkey = pickle_string_to_object(
                    key_data['privkey'])
                self.keys_received_event.set()  # Sblocca il thread principale
                ta_sio.disconnect()

            try:
                ta_sio.connect(ta_address, transports=['websocket'])
                ta_sio.emit('request_keys')
                # Aspettiamo che le chiavi vengano ricevute (con un timeout)
                keys_were_set = self.keys_received_event.wait(timeout=30)
                if not keys_were_set:
                    self.logger.error(
                        "CRITICAL: Did not receive keys from TA within timeout.")
                    exit(1)
            except Exception as e:
                self.logger.error(
                    "CRITICAL: Failed to connect or get keys from TA: %s", e)
                exit(1)

        # Una volta ottenute le chiavi (o se la crittografia è disabilitata), procediamo come prima
        self._initialize_model_and_report_ready()

    def _initialize_model_and_report_ready(self):
        """Initializes the local model and reports back to the main server."""
        self.logger.info("Initializing local model.")
        self.local_model = ConvolutionalNet(
            self.dataset_path,
            self.config['model_name'],
            self.config['device'],
            self.config['num_custom_layers']
        )
        self.logger.info("Local model initialized. Calculating data stats...")
        samples_per_class = self.local_model.get_samples_per_class()

        self.logger.info(
            "Stats calculated. Sending 'client_ready' to the main server.")
        self.sio.emit('client_ready', {
                      'samples_per_class': object_to_pickle_string(samples_per_class)})

    def _on_distribute_calibration(self, data: Dict):
        """Receives and sets the static calibration term from the server."""
        self.logger.info("Received static calibration term from the server.")
        calibration_val = pickle_string_to_object(data['calibration_val'])
        self.local_model.set_calibration_term(calibration_val)

    def _decrypt_weights_if_needed(self, weights_data: str, round_num: int) -> list:
        """Decrypts weights received from the server if encryption is enabled."""
        weights = pickle_string_to_object(weights_data)
        if self.encryption_mode != 'no_encryption' and round_num > 0:
            self.logger.info(
                "Decrypting aggregated weights received from the server...")
            try:
                weights = decrypt_weights(
                    self.paillier_privkey, weights, logger=self.logger)
                self.logger.info("Decryption completed successfully.")
                self.logger.info("Decryption completed successfully.")
            except Exception as e:
                self.logger.error(
                    "An error occurred during weight decryption: %s", e, exc_info=True)
                # Potentially emit a failure event to the server here
                return None
        return weights

    def _on_request_update(self, data: Dict):
        """
        Handler for 'request_update' event. Starts a background thread for the heavy lifting.
        """
        self.logger.info(
            "Received model update request for round %s. Starting worker thread.", data['round_number'])

        # Crea e avvia un thread separato per l'addestramento e la cifratura
        worker_thread = threading.Thread(
            target=self._update_worker, args=(data,))
        # Permette al programma principale di uscire anche se il thread è in esecuzione
        worker_thread.daemon = True
        worker_thread.start()

    def _update_worker(self, data: Dict):
        """
        This function runs in a separate thread to handle training and encryption.
        """
        try:
            self.logger.info(
                "Worker thread started for round %s.", data['round_number'])
            final_weights = self._process_server_weights(data)

            if final_weights is None:
                self.logger.error(
                    "Worker thread: Failed to obtain valid weights.")
                return

            self.local_model.set_weights(final_weights)

            _, train_map, train_loss, train_size = self.local_model.train(
                epochs=data['epochs'],
                lr=data['learning_rate'],
                batch_size=data['batch_size'],
                algorithm=self.config.get("aggregation_algorithm", "FedAvg"),
                global_weights=final_weights,
                mu=self.config.get("fedprox_mu", 0.0)
            )

            local_weights = self.local_model.get_weights()

            if self.encryption_mode != 'no_encryption':
                self.logger.info(
                    "Worker thread: Encrypting local model weights...")
                weights_to_send = encrypt_weights(
                    self.paillier_pubkey,
                    local_weights,
                    encryption_mode=self.encryption_mode,
                    logger=self.logger
                )
            else:
                weights_to_send = local_weights

            response = {
                'round_number': data['round_number'],
                'train_loss': train_loss,
                'avg_f1': np.mean(train_map['f1_score']),
                'avg_acc': np.mean(train_map['accuracy']),
                'train_size': train_size,
                'weights': object_to_pickle_string(weights_to_send)
            }

            self.logger.info(
                "Worker thread: Sending client update to the server for round %s.", data['round_number'])

            pickled_weights = object_to_pickle_string(weights_to_send)
            payload_size_kb = len(pickled_weights.encode('utf-8')) / 1024
            self.logger.info(
                f"Payload size for round {data['round_number']} is approximately {payload_size_kb:.2f} KB")
            response['weights'] = pickled_weights
            self.sio.emit('client_update', response)

            self.logger.info(
                "--- Worker thread Round %s Training Summary ---", data['round_number'])
            self.logger.info("Client Train Loss: %.4f", train_loss)
            self.logger.info("Average F1 Score: %.4f", response['avg_f1'])
            self.logger.info("Average Accuracy Score: %.4f",
                             response['avg_acc'])
            self.logger.info("-------------------------------------------")

        except Exception as e:
            self.logger.error(
                "An error occurred in the update worker thread: %s", e, exc_info=True)
            # Potresti voler emettere un evento di errore al server qui
            # self.sio.emit('client_error', {'round': data['round_number'], 'error': str(e)})

    def _on_stop_and_eval(self, data: Dict):
        """Handler to evaluate the final aggregated model."""
        self.logger.info(
            "Received final aggregated model from server for evaluation.")

        final_weights = self._process_server_weights(data)

        self.local_model.set_weights(final_weights)
        self.logger.info("Evaluating the final model.")

        valid_loss, metric_score, _, test_size = self.local_model.validate(
            data['batch_size'])

        response = {
            'test_loss': valid_loss,
            'test_f1': metric_score['f1_score'],
            'test_acc': metric_score['accuracy'],
            'test_prec': metric_score['precision'],
            'test_recall': metric_score['recall'],
            'test_size': test_size,
        }
        self.logger.info("Sending final evaluation to the server.")
        self.sio.emit('client_eval', response)

        if data.get('STOP', False):
            self.logger.info(
                "Federated training finished. Shutting down client.")
            exit(0)

    def _on_check_client_resource(self, data: Dict):
        """Handler for server resource check."""
        self.logger.info(
            "Received resource check request for round %s.", data['round_number'])
        load_average = 0.15
        response = {
            'round_number': data['round_number'],
            'load_rate': load_average
        }
        self.sio.emit('check_client_resource_done', response)
