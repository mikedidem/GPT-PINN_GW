import argparse
import json
import numpy as np
import torch
import os
import logging
from datetime import datetime
from typing import Dict, Any
from SC_data import load_or_generate_data_coupled
from SC_train import train_gpt_pinn_coupled_2D
from SC_test import run_tests_coupled_2D

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
print_sep = "*" * 70


def setup_logging(log_dir: str, log_level: int = logging.INFO):
    os.makedirs(log_dir, exist_ok=True)
    log_filename = datetime.now().strftime("log_SC_coupled_%Y-%m-%d_%H-%M-%S.log")
    log_filepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger()
    logger.setLevel(log_level)
    for handler in logger.handlers[:]: logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_filepath, mode='a', encoding='utf-8')
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler()
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logging.info(f"Log messages will be saved to: {log_filepath}")


def setup_environment(config: Dict[str, Any]) -> torch.device:
    seed = config.get('seed', 1234)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_str = config.get('device', 'cpu')

    if torch.cuda.is_available() and "cuda" in device_str.lower():
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda")
        logging.info(f"CUDA available. Using device: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device("cpu")
        logging.info("CUDA not available. Using CPU.")

    data_dir = config.get('data_dir', './results_data_SC_coupled/')
    os.makedirs(data_dir, exist_ok=True)
    logging.info(f"Data and results will be saved in: {data_dir}")
    return device

def sample_2D_parameters(config: Dict[str, Any]) -> np.ndarray:
    params_cfg = config.get('params_coupled_2D', {})
    k_range = params_cfg.get('k_physical_range', [1e-13, 1e-11])
    d_range = params_cfg.get('D_physical_range', [1e-3, 1e-1])
    num_k = params_cfg.get('num_k_samples', 11)
    num_d = params_cfg.get('num_D_samples', 11)

    k_vals = np.logspace(np.log10(k_range[0]), np.log10(k_range[1]), num_k, base=10.0)
    d_vals = np.logspace(np.log10(d_range[0]), np.log10(d_range[1]), num_d, base=10.0)

    grid_k, grid_d = np.meshgrid(k_vals, d_vals)
    param_candidate_set = np.vstack([grid_k.ravel(), grid_d.ravel()]).T

    logging.info(f"Created a 2D parameter grid with {len(param_candidate_set)} candidate (k, D) pairs.")
    return param_candidate_set.astype(np.float32)

def save_results(config: Dict[str, Any], data: Dict[str, Any], training_results: Dict[str, Any],
                 test_results: Dict[str, Any], param_k_test: np.ndarray):
    data_dir = config.get('data_dir', './results_data_SC_coupled/')
    logging.info(f"{print_sep}\nStarting to save results to directory: {data_dir}")
    os.makedirs(data_dir, exist_ok=True)

    if training_results and training_results.get('trained_neuron_count', 0) > 0:
        trained_count = training_results['trained_neuron_count']
        np.savetxt(os.path.join(data_dir, "neurons_kD_physical.dat"),
                   training_results['neurons_kD_physical'][:trained_count], header="k_physical\tD_physical", fmt="%.6e")
        np.savetxt(os.path.join(data_dir, "max_losses_offline_gen.dat"),
                   training_results['loss_history_offline_gen'], fmt="%.6e")
        np.savetxt(os.path.join(data_dir, "total_training_time.dat"),
                   np.array([training_results['total_training_time_hours']]))

    if 'xt_test' in data: np.savetxt(os.path.join(data_dir, "xt_test_normalized.dat"), data['xt_test'].cpu().numpy())
    if param_k_test is not None and len(param_k_test) > 0:
        np.savetxt(os.path.join(data_dir, "test_kD_physical_values.dat"), param_k_test, header="k_physical\tD_physical",
                   fmt="%.6e")

    if test_results.get('gpt_results'):
        gpt_res = test_results['gpt_results']
        for key, val in gpt_res.items():
            if key != 'loss_histories':
                if val is not None: np.savetxt(os.path.join(data_dir, f"gpt_test_{key}.dat"), val)
        if 'loss_histories' in gpt_res and gpt_res['loss_histories'].size > 0:
            np.savetxt(os.path.join(data_dir, "gpt_loss_history.dat"), gpt_res['loss_histories'], fmt="%.6e")

    if test_results.get('pinn_results'):
        pinn_res = test_results['pinn_results']
        for key, val in pinn_res.items():
            if key != 'loss_histories':
                if val is not None: np.savetxt(os.path.join(data_dir, f"pinn_test_{key}.dat"), val)
        if 'loss_histories' in pinn_res and pinn_res['loss_histories'].size > 0:
            np.savetxt(os.path.join(data_dir, "pinn_loss_history.dat"), pinn_res['loss_histories'], fmt="%.6e")

    config_to_save = {k: v for k, v in config.items() if not isinstance(v, torch.device)}
    config_save_path = os.path.join(data_dir, "config_SC_coupled.json")
    try:
        with open(config_save_path, 'w', encoding='utf-8') as f:
            json.dump(config_to_save, f, indent=4, ensure_ascii=False,
                      default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)
        logging.info(f"Configuration saved to: {config_save_path}")
    except Exception as e:
        logging.error(f"Error saving configuration file: {e}")
    logging.info("Results saving complete.")


def main(config: Dict[str, Any]):
    log_dir = config.get('data_dir', './results_data_SC_coupled/')
    log_level = getattr(logging, config.get('logging', {}).get('level', 'INFO').upper(), logging.INFO)
    setup_logging(log_dir=log_dir, log_level=log_level)

    start_time_main = datetime.now()
    logging.info(f"Program started (2D Coupled Problem): {start_time_main.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(print_sep)

    device = setup_environment(config)
    config['device_obj'] = device

    try:
        data = load_or_generate_data_coupled(config, device)
    except Exception as e:
        logging.error(f"Fatal error during data preparation: {e}", exc_info=True)
        return

    try:
        param_candidate_set = sample_2D_parameters(config)
    except Exception as e:
        logging.error(f"Fatal error during parameter sampling: {e}", exc_info=True)
        return

    training_results = None
    try:
        training_results = train_gpt_pinn_coupled_2D(config, data, param_candidate_set, device)
        if not training_results or training_results.get('trained_neuron_count', 0) == 0:
            logging.error("GPT-PINN training failed or produced no neurons. Terminating.")
            return
    except Exception as e:
        logging.error(f"Fatal error during GPT-PINN training: {e}", exc_info=True)
        return

    time_final_eval = training_results.get('time_final_eval_min', 0.0)
    trained_count = training_results.get('trained_neuron_count', 0)
    total_train_time = training_results.get('total_training_time_hours', 0.0)
    neuron_params = training_results.get('neurons_kD_physical', np.array([]))
    loss_history = training_results.get('loss_history_offline_gen', np.array([]))

    logging.info(f"Time to calculate final system loss: {time_final_eval:.2f} min.")
    logging.info(print_sep)
    logging.info("GPT-PINN training phase (Coupled Problem) finished.")
    logging.info(f"Total training time: {total_train_time:.2f} hours")
    logging.info(f"Actual number of trained neurons: {trained_count}")
    logging.info("Final physical (k, D) values of trained neurons:")
    logging.info(f"\n{neuron_params}")
    logging.info("Max loss history during offline generation/final evaluation:")
    logging.info(f"\n{loss_history}")

    param_test_set = np.array([])
    try:
        remaining_params = training_results.get('param_kD_train_remaining', np.array([]))
        num_test_cases = config.get('testing', {}).get('num_test_cases', 20)
        if len(remaining_params) < num_test_cases:
            logging.warning(
                f"Remaining params ({len(remaining_params)}) < requested test cases ({num_test_cases}). Using all remaining.")
            param_test_set = remaining_params
        elif len(remaining_params) > 0:
            chosen_indices = np.random.choice(len(remaining_params), num_test_cases, replace=False)
            param_test_set = remaining_params[chosen_indices]
        logging.info(f"Selected {len(param_test_set)} (k, D) pairs for testing.")
    except Exception as e:
        logging.error(f"Error creating test parameter set: {e}", exc_info=True)

    test_results = {"gpt_results": None, "pinn_results": None}
    if len(param_test_set) > 0:
        try:
            test_results = run_tests_coupled_2D(config, data, param_test_set, training_results, device)
        except Exception as e:
            logging.error(f"Error during testing phase: {e}", exc_info=True)
    else:
        logging.warning("Test parameter set is empty. Skipping testing.")

    try:
        save_results(config, data, training_results, test_results, param_test_set)
    except Exception as e:
        logging.error(f"Error during results saving: {e}", exc_info=True)

    except Exception as e:
        logging.error(f"Error during plotting phase: {e}", exc_info=True)

    end_time_main = datetime.now()
    logging.info(f"{print_sep}\nProgram finished (2D Coupled Problem): {end_time_main.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Total execution time: {end_time_main - start_time_main}\n{print_sep}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run GPT-PINN for 2D parameterized coupled flow-transport problem.")
    parser.add_argument("--config", type=str, default="config_SC_coupled.json",
                        help="Path to the unified configuration file.")
    args = parser.parse_args()

    config_from_file = {}
    if os.path.exists(args.config):
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config_from_file = json.load(f)
            logging.info(f"Loaded configuration from {args.config}")
        except Exception as e:
            logging.error(f"Failed to load or parse {args.config}: {e}. Using default configuration.")
    else:
        logging.warning(f"Configuration file not found at {args.config}. Using default in-code configuration.")

    default_config = {
        "seed": 1234,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "data_dir": "./results_data_SC_coupled/",
        "physical_seepage": {
            "k_physical_range": [1e-13, 1e-11],
            "rho_f": 1000.0, "mu": 1e-3, "g": 9.81,
            "alpha_compressibility": 1e-8, "beta_compressibility": 4.5e-10, "porosity_n": 0.35,
            "L_char": 100.0, "T_char_days": 100.0, "H_char": 12.0,
            "ic_H_A": 11.0,
            "ic_H_B": 0.01,
            "bc_H_left_base": 11.0,
            "bc_H_left_amplitude": 1.0,
            "bc_H_left_period_days": 100.0,
            "bc_H_right_const": 10.0,
        },
        "physical_coupled": {
            "D_physical_range": [1e-3, 1e-1],
            "R1": 2.0, "R2": 2.5, "k1": 1.0, "k2": 0.2,
            "L": 100.0, "T_total": 100.0,
            "C0_ref1": 300.0, "C0_ref2": 200.0,
            "ic_a": 80.0, "ic_b": 0.1
        },
        "domain": {"Xi": 0.0, "Xf": 1.0, "Ti": 0.0, "Tf": 1.0},
        "sampling": {"Nc_residual": 100, "N_test": 100, "BC_pts": 100, "IC_pts": 100},
        "params_coupled_2D": {
            "num_k_samples": 11,
            "num_D_samples": 11
        },
        "pinn_coupled": {
            "layers_flow": [2, 32, 32, 32, 32, 1],
            "layers_transport": [2, 32, 32, 32, 32, 2],
            "lr": 1e-3, "epochs": 100000, "tol": 1e-5,
            "scheduler": {
                "patience": 3000,
                "factor": 0.5
            },
            "loss_weights": {
                'r_H': 1.0, 'ic_H': 5.0, 'bc_H': 5.0,
                'r_c1': 1.0, 'r_c2': 1.0, 'ic_c': 10.0, 'bc_c': 5.0
            }
        },
        "gpt": {"num_neurons": 8, "epochs_gpt_offline": 500, "lr_gpt_offline": 0.01},
        "testing": {
            "num_test_cases": 20,
            "epochs_gpt_test": 300,
            "lr_gpt_test": 0.01,
            "log_interval_gpt_test": 20,
            "log_interval_pinn_test": 2000
        },
        "logging": {"level": "INFO", "pinn_log_interval": 5000}
    }


    def update_dict_recursive(d, u):
        for k, v in u.items():
            if isinstance(v, dict):
                d[k] = update_dict_recursive(d.get(k, {}), v)
            else:
                d[k] = v
        return d


    final_config = update_dict_recursive(default_config, config_from_file)
    main(final_config)