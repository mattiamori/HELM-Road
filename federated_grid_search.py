import json
import threading
import time
import itertools
import requests
from requests.exceptions import ConnectionError
import socketio

import csv
import os
from typing import Dict, List, Any, Generator
import multiprocessing
import queue  # Importato per la gestione delle eccezioni della coda
from trusted_authority import TrustedAuthority
import federated_server
import run_multiple_clients

DEBUG = False
# Definisce quante esecuzioni di grid search lanciare in parallelo.
NUM_PARALLEL_EXECUTIONS = 1
# Path to the grid search configuration file
GRID_SEARCH_CONFIG_PATH = 'cfg/grid_search_config.json'


def wait_for_socketio_ready(url, timeout=30):
    """
    Attende che il server SocketIO sia raggiungibile e pronto
    tentando una connessione client.
    """
    sio = socketio.Client(reconnection=False)  # Non ritentare la connessione
    ready_flag = threading.Event()

    @sio.event
    def connect():
        nonlocal ready_flag
        ready_flag.set()  # Imposta il flag se la connessione ha successo
        sio.disconnect()  # Disconnetti immediatamente

    start_time = time.time()
    print(f"    Checking SocketIO readiness at {url}...")

    while time.time() - start_time < timeout:
        try:
            sio.connect(url, transports=['websocket', 'polling'])
            # Aspetta che l'evento 'connect' sia triggerato. Il timeout totale è gestito dal while.
            if ready_flag.wait(timeout=1):  # Aspetta al massimo 1 secondo per il connect
                print(f"    Server at {url} is SocketIO ready.")
                return True
        except Exception:
            # Se la connessione fallisce o timeout, attendi e riprova
            pass
        finally:
            if sio.connected:
                sio.disconnect()
            time.sleep(1)  # Breve pausa prima di riprovare

    print(f"    Server at {url} did not become SocketIO ready within {timeout} seconds.")
    return False

def load_json(filename: str) -> Dict:
    """Loads a JSON file."""
    with open(filename) as f:
        return json.load(f)


def load_executed_configs(csv_path: str, lock: multiprocessing.Lock) -> List[Dict]:
    """
    Loads previously executed configurations from a shared CSV file using a lock.
    """
    lock.acquire()
    try:
        if not os.path.exists(csv_path):
            return []

        executed_configs = []
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                typed_row = {}
                for key, value in row.items():
                    if value is None or value == '':
                        typed_row[key] = value
                        continue
                    try:
                        typed_row[key] = float(value)
                    except (ValueError, TypeError):
                        typed_row[key] = value
                executed_configs.append(typed_row)
        return executed_configs
    finally:
        lock.release()


def append_results_to_csv(csv_path: str, run_summary: Dict, lock: multiprocessing.Lock):
    """
    Appends a run summary to the shared CSV file using a lock.
    """
    lock.acquire()
    try:
        file_exists = os.path.exists(csv_path)
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=run_summary.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(run_summary)
    finally:
        lock.release()


def is_config_duplicate(config_to_check: Dict, existing_configs: List[Dict]) -> bool:
    """
    Checks if a configuration has already been executed using an intelligent
    comparison for numeric values.
    """
    for existing_config in existing_configs:
        is_match = True
        # Confronta solo le chiavi presenti in config_to_check
        for key, value_to_check in config_to_check.items():
            existing_value = existing_config.get(key)

            if existing_value is None:  # Se la chiave non esiste nel CSV, non può essere un match
                is_match = False
                break

            try:
                if float(value_to_check) != float(existing_value):
                    is_match = False
                    break
            except (ValueError, TypeError):
                if str(value_to_check) != str(existing_value):
                    is_match = False
                    break
        if is_match:
            return True
    return False


def generate_configurations(grid_config: Dict) -> Generator[Dict[str, Any], None, None]:
    """
    Generates all possible hyperparameter configurations from the grid search file.
    """
    fixed_params = {k: v for k, v in grid_config.items() if not isinstance(v, list)}
    search_space = {k: v for k, v in grid_config.items() if isinstance(v, list)}

    if not search_space:
        yield fixed_params
        return

    keys, values = zip(*search_space.items())
    for combo in itertools.product(*values):
        config = fixed_params.copy()
        config.update(dict(zip(keys, combo)))
        yield config


def start_server_thread(config: Dict, server_instance_ref: List) -> None:
    """Initializes and runs the FederatedServer in a separate thread."""
    worker_id = config.get('worker_id', 'N/A')
    port = config['port']
    print(f"[Worker {worker_id}] Starting server thread on port {port}...")
    try:
        server = federated_server.FederatedServer(config)
        server_instance_ref.append(server)
        server.run()
    except Exception as e:
        # QUESTA PARTE È CRUCIALE: stamperà l'errore che causa il crash
        print(f"!!!!!!!!!! [Worker {worker_id}] SERVER THREAD CRASHED on port {port} !!!!!!!!!!!")
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()  # Stampa la traccia completa dell'errore

    print(f"[Worker {worker_id}] Server thread has finished.")

# NUOVA FUNZIONE per avviare la Trusted Authority
def start_ta_thread(config: Dict, ta_instance_ref: List) -> None:
    """Initializes and runs the TrustedAuthority in a separate thread."""
    print(f"[Worker {config.get('worker_id', 'N/A')}] Starting TA thread on port {config['ta_port']}...")
    ta = TrustedAuthority(host=config['ip_address'], port=config['ta_port'])
    ta_instance_ref.append(ta) # Salva l'istanza per poterla chiudere dopo
    ta.run()
    print(f"[Worker {config.get('worker_id', 'N/A')}] TA thread has finished.")


def run_grid_search_worker(
        worker_id: int,
        task_queue: multiprocessing.JoinableQueue,
        base_config: Dict,
        csv_lock: multiprocessing.Lock
) -> None:
    """
    Main driver for a single grid search process. It fetches configurations from
    a shared queue and executes them.
    """
    print(f"--- Starting Grid Search Worker {worker_id} ---")

    base_splitting_dir = base_config.get('splitting_dir', 'dataset/Clients')
    worker_splitting_dir = f"{base_splitting_dir}_run_{worker_id}"
    worker_log_dir = f"logs_run_{worker_id}"
    worker_plot_dir = f"static/Image_run_{worker_id}"

    os.makedirs(worker_splitting_dir, exist_ok=True)
    os.makedirs(worker_log_dir, exist_ok=True)
    os.makedirs(worker_plot_dir, exist_ok=True)

    shared_csv_path = os.path.join(base_config['csv_output_path'], "training_parameters.csv")

    while True:
        try:
            config = task_queue.get()

            if config is None:
                print(f"--- Worker {worker_id} received sentinel. Shutting down. ---")
                break

            print("\n" + "#" * 70)
            print(f"### [Worker {worker_id}] PROCESSING NEW CONFIGURATION ###")
            print(json.dumps({k: v for k, v in config.items() if k in base_config and isinstance(base_config[k], list)},
                             indent=2))
            print("#" * 70)

            # ASSEGNAZIONE DELLE PORTE E DEI PATH
            config['worker_id'] = worker_id
            config['port'] = base_config['port'] + worker_id
            config['ta_port'] = base_config['port'] + worker_id + 100  # Porta dedicata per la TA
            config['splitting_dir'] = worker_splitting_dir
            config['log_dir'] = worker_log_dir
            config['plot_dir'] = worker_plot_dir

            # NOTA: questo controllo rimane qui come ulteriore sicurezza,
            # ma la logica principale è ora nel main.
            if config.get('aggregation_algorithm') != "FedProx":
                config['fedprox_mu'] = 0.0

            config["MIN_NUM_WORKERS"] = int(config['num_clients'] * config['models_percentage'])

            # AVVIO DELLA TRUSTED AUTHORITY
            ta_instance_ref = []
            ta_thread = threading.Thread(target=start_ta_thread, args=(config, ta_instance_ref))
            ta_thread.start()
            time.sleep(3)

            # AVVIO DEL SERVER FEDERATO
            server_instance_ref = []
            server_thread = threading.Thread(target=start_server_thread, args=(config, server_instance_ref))
            server_thread.start()
            server_url = f"http://{config['ip_address']}:{config['port']}"
            print(f"[Worker {worker_id}] Waiting for server at {server_url} to be ready...")

            if wait_for_socketio_ready(server_url):
                run_multiple_clients.main(config, config['splitting_dir'])
            else:
                print(f"[Worker {worker_id}] Server failed to start. Skipping this run.")

            # Attendi che il server principale abbia finito (perché i client hanno terminato)
            server_thread.join()
            print(f"[Worker {worker_id}] Federated Server thread has joined.")

            # Ora, spegni la Trusted Authority in modo pulito
            try:
                print(f"[Worker {worker_id}] Attempting to shut down the Trusted Authority...")
                # Disabilita la riconnessione per un arresto rapido
                sio_client = socketio.Client(reconnection=False)
                ta_address = f"http://{config['ip_address']}:{config['ta_port']}"
                sio_client.connect(ta_address, transports=['websocket'])
                sio_client.emit('shutdown_ta')
                time.sleep(1)
                sio_client.disconnect()
                print(f"[Worker {worker_id}] Shutdown signal sent successfully to TA.")
            except Exception as e:
                print(f"[Worker {worker_id}] Could not send shutdown signal to TA: {e}")

            # 2. AGGIUNGERE join() per il thread della TA.
            #    Questo fa sì che il worker attenda che la TA si sia spenta del tutto
            #    prima di procedere (e potenzialmente terminare).
            ta_thread.join(timeout=15)  # Aggiungi un timeout per sicurezza
            if ta_thread.is_alive():
                print(f"[Worker {worker_id}] WARNING: TA thread did not shut down cleanly.")
            else:
                print(f"[Worker {worker_id}] Trusted Authority thread has joined successfully.")

            # --- FINE MODIFICHE ---

            if server_instance_ref:
                server_instance = server_instance_ref[0]
                run_summary = server_instance.aggregator.get_run_summary()
                if run_summary:
                    print(f"[Worker {worker_id}] Writing run summary to shared CSV file.")
                    append_results_to_csv(shared_csv_path, run_summary, csv_lock)

            time.sleep(1)

        except queue.Empty:
            print(f"--- [Worker {worker_id}] Queue is empty. Waiting... ---")
            time.sleep(2)
            continue
        finally:
            task_queue.task_done()


def main():
    """
    Launcher principale: genera tutte le configurazioni, le mette in una coda
    e avvia i processi worker in parallelo per consumarle.
    """
    base_grid_config = load_json(GRID_SEARCH_CONFIG_PATH)

    csv_lock = multiprocessing.Lock()
    task_queue = multiprocessing.JoinableQueue()

    shared_csv_path = os.path.join(base_grid_config['csv_output_path'], "training_parameters.csv")
    os.makedirs(base_grid_config['csv_output_path'], exist_ok=True)

    executed_configs = load_executed_configs(shared_csv_path, csv_lock)
    print(f"Found {len(executed_configs)} previously executed configurations in '{shared_csv_path}'.")

    search_space_keys = {k for k, v in base_grid_config.items() if isinstance(v, list)}

    configs_to_run_count = 0
    total_generated_configs = 0

    for config in generate_configurations(base_grid_config):
        total_generated_configs += 1

        if config.get('aggregation_algorithm') != "FedProx":
            config['fedprox_mu'] = 0.0
        config_to_check = {key: config[key] for key in search_space_keys if key in config}

        if is_config_duplicate(config_to_check, executed_configs):
            continue

        task_queue.put(config)
        executed_configs.append(config_to_check)
        configs_to_run_count += 1

    print(f"Generated {total_generated_configs} total configurations.")
    print(f"Skipped {total_generated_configs - configs_to_run_count} already executed or redundant configurations.")
    print(f"Adding {configs_to_run_count} new unique configurations to the execution queue.")

    if task_queue.empty():
        print("=== No new configurations to run. Exiting. ===")
        return

    processes = []
    print(f"\n=== Starting {NUM_PARALLEL_EXECUTIONS} Grid Search workers in parallel ===")

    for i in range(NUM_PARALLEL_EXECUTIONS):
        process = multiprocessing.Process(
            target=run_grid_search_worker,
            args=(i, task_queue, base_grid_config, csv_lock)
        )
        processes.append(process)
        process.start()

    task_queue.join()

    for _ in range(NUM_PARALLEL_EXECUTIONS):
        task_queue.put(None)

    for process in processes:
        process.join()

    print("\n=== All parallel executions have finished. ===")


if __name__ == '__main__':
    # Necessario per la creazione di processi su Windows/macOS
    multiprocessing.set_start_method('spawn', force=True)
    main()