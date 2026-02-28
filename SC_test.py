import torch
import time
import numpy as np
import logging
from typing import Dict, Any, List

from SC_models import NN_FlowAndTransport
from SC_train import pinn_train_flow_transport
from SC_optimizer import GradientDescentOptimizer2D

logger = logging.getLogger(__name__)
print_sep = "*" * 70

def pinn_test_2D(
        param_kD_test_set: np.ndarray,
        data: Dict[str, Any],
        config: Dict[str, Any],
        device: torch.device
) -> Dict[str, Any]:
    num_test_cases = len(param_kD_test_set)
    sol_H = np.zeros((data['sizes']['test'], num_test_cases))
    sol_c1 = np.zeros((data['sizes']['test'], num_test_cases))
    sol_c2 = np.zeros((data['sizes']['test'], num_test_cases))
    times = np.zeros(num_test_cases)
    all_loss_histories = []

    record_interval = config.get('testing', {}).get('log_interval_pinn_test', 2000)

    logger.info(f"Starting PINN Retraining Benchmark for {num_test_cases} test cases...")
    total_time_sec = 0.0
    for i, (k_test, D_test) in enumerate(param_kD_test_set):
        t_start_case = time.time()
        logger.info(f"  PINN Test Case {i + 1}/{num_test_cases}: k={k_test:.2e}, D={D_test:.2e}")

        pinn_case = NN_FlowAndTransport(config, k_physical=k_test, D_physical=D_test).to(device)
        pinn_case = torch.compile(pinn_case)

        full_loss_history = pinn_train_flow_transport(pinn_case, data, config)

        if full_loss_history:
            sampled_history = full_loss_history[::record_interval]
            if (len(full_loss_history) - 1) % record_interval != 0:
                sampled_history.append(full_loss_history[-1])
        else:
            sampled_history = []
        all_loss_histories.append(sampled_history)

        with torch.no_grad():
            H_pred, C_pred = pinn_case(data['xt_test'])
            sol_H[:, i] = H_pred.squeeze().cpu().numpy()
            sol_c1[:, i] = C_pred[:, 0].squeeze().cpu().numpy()
            sol_c2[:, i] = C_pred[:, 1].squeeze().cpu().numpy()

        elapsed_sec = time.time() - t_start_case
        total_time_sec += elapsed_sec
        times[i] = total_time_sec / 3600.0
        logger.info(f"  Case finished in {elapsed_sec:.2f}s. Cumulative time: {times[i]:.3f} hr.")

    if all_loss_histories:
        max_len = max(len(h) for h in all_loss_histories)
        padded_histories = np.full((max_len, num_test_cases), np.nan)
        for i, h in enumerate(all_loss_histories):
            padded_histories[:len(h), i] = h
    else:
        padded_histories = np.array([])

    return {"solutions_H": sol_H, "solutions_c1": sol_c1, "solutions_c2": sol_c2, "times": times,
            "loss_histories": padded_histories}

def gpt_test_2D(
        param_kD_test_set: np.ndarray,
        training_results: Dict[str, Any],
        data: Dict[str, Any],
        config: Dict[str, Any],
        device: torch.device
) -> Dict[str, Any]:
    num_test_cases = len(param_kD_test_set)
    test_cfg = config['testing']
    record_interval_gpt = test_cfg.get('log_interval_gpt_test', 20)

    op_tensors = {
        'H': training_results['precomputed_tensors_H'],
        'c1': training_results['precomputed_tensors_c1'],
        'c2': training_results['precomputed_tensors_c2']
    }
    sol_H = np.zeros((data['sizes']['test'], num_test_cases))
    sol_c1 = np.zeros((data['sizes']['test'], num_test_cases))
    sol_c2 = np.zeros((data['sizes']['test'], num_test_cases))
    times = np.zeros(num_test_cases)
    all_loss_histories = []

    logger.info(f"Starting GPT-PINN Online Testing for {num_test_cases} cases...")
    total_time_sec = 0.0
    for i, (k_test, D_test) in enumerate(param_kD_test_set):
        t_start_case = time.time()
        logger.info(f"  GPT Test Case {i + 1}/{num_test_cases}: k={k_test:.2e}, D={D_test:.2e}")

        optimizer = GradientDescentOptimizer2D(
            k_physical_cand=k_test, D_physical_cand=D_test,
            op_tensors=op_tensors, data=data, config=config,
            lr_gpt=test_cfg['lr_gpt_test'], epochs_gpt=test_cfg['epochs_gpt_test']
        )

        initial_coeffs = torch.zeros(training_results['trained_neuron_count'], device=device)
        final_coeffs, loss_history = optimizer.update(initial_coeffs, record_interval=record_interval_gpt)
        all_loss_histories.append(loss_history)
        final_coeffs = final_coeffs.unsqueeze(1)

        with torch.no_grad():
            sol_H[:, i] = (op_tensors['H']['out_test'] @ final_coeffs).squeeze().cpu().numpy()
            sol_c1[:, i] = (op_tensors['c1']['out_test'] @ final_coeffs).squeeze().cpu().numpy()
            sol_c2[:, i] = (op_tensors['c2']['out_test'] @ final_coeffs).squeeze().cpu().numpy()

        elapsed_sec = time.time() - t_start_case
        total_time_sec += elapsed_sec
        times[i] = total_time_sec / 3600.0
        logger.info(f"  Case finished in {elapsed_sec:.4f}s. Cumulative time: {times[i]:.4f} hr.")

    if all_loss_histories:
        max_len = max(len(h) for h in all_loss_histories)
        padded_histories = np.full((max_len, num_test_cases), np.nan)
        for i, h in enumerate(all_loss_histories):
            padded_histories[:len(h), i] = h
    else:
        padded_histories = np.array([])

    return {"solutions_H": sol_H, "solutions_c1": sol_c1, "solutions_c2": sol_c2, "times": times,
            "loss_histories": padded_histories}

def run_tests_coupled_2D(
        config: Dict[str, Any],
        data: Dict[str, Any],
        param_kD_test: np.ndarray,
        training_results: Dict[str, Any],
        device: torch.device
) -> Dict[str, Any]:
    if param_kD_test is None or len(param_kD_test) == 0:
        logger.warning("Test set is empty. Skipping testing phase.")
        return {}
    if training_results.get('trained_neuron_count', 0) == 0:
        logger.error("No GPT neurons were trained. Cannot run tests.")
        return {}

    logger.info(f"{print_sep}\nStarting Testing Phase (2D Coupled Problem)...")
    gpt_results = gpt_test_2D(param_kD_test, training_results, data, config, device)
    pinn_results = pinn_test_2D(param_kD_test, data, config, device)

    logger.info("Testing phase finished.")
    return {"gpt_results": gpt_results, "pinn_results": pinn_results}