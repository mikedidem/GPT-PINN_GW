import numpy as np
import torch
import time
import logging
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Tuple, Dict, Any, List, Optional

from SC_models import NN_FlowAndTransport
from SC_optimizer import GradientDescentOptimizer2D

logger = logging.getLogger(__name__)
print_sep = "*" * 70

def pinn_train_flow_transport(
        PINN: NN_FlowAndTransport,
        data: Dict[str, Any],
        config: Dict[str, Any]
) -> List[float]:
    device = next(PINN.parameters()).device
    pinn_config = config['pinn_coupled']
    weights = pinn_config['loss_weights']

    optimizer = torch.optim.Adam(PINN.parameters(), lr=pinn_config['lr'])

    scheduler_cfg = pinn_config.get('scheduler', {})
    patience = scheduler_cfg.get('patience', 3000)
    factor = scheduler_cfg.get('factor', 0.5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=factor, patience=patience, verbose=False)

    log_interval = config.get('logging', {}).get('pinn_log_interval', 5000)

    losses_history = []

    logger.info(f"Starting coupled PINN training for k={PINN.k_physical:.2e}, D={PINN.D_physical:.2e}...")

    num_epochs = pinn_config['epochs']
    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()

        loss_outputs = PINN.loss(data)
        total_loss = loss_outputs[0]

        if torch.isnan(total_loss):
            logger.error(f"Epoch {epoch}: NaN loss detected. Stopping training.")
            break

        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss)

        losses_history.append(total_loss.item())

        if epoch % log_interval == 0 or epoch == num_epochs:
            current_lr = optimizer.param_groups[0]['lr']
            log_msg_main = f"  Epoch {epoch}/{num_epochs}, Loss: {total_loss.item():.4e}, LR: {current_lr:.3e}"

            unweighted_losses = {
                'r_H': loss_outputs[1].item(), 'r_c1': loss_outputs[2].item(), 'r_c2': loss_outputs[3].item(),
                'ic_H': loss_outputs[4].item(), 'ic_c': loss_outputs[5].item(),
                'bc_H': loss_outputs[6].item(), 'bc_c': loss_outputs[7].item()
            }
            log_msg_unweighted = "    Unweighted:"
            for name, loss_val in unweighted_losses.items():
                weight = weights.get(name, 1.0)
                log_msg_unweighted += f" {name}={loss_val:.3e}(w={weight})"
            logger.info(log_msg_main)
            logger.info(log_msg_unweighted)

        if total_loss.item() < pinn_config['tol']:
            logger.info(f"Loss below tolerance {pinn_config['tol']} at epoch {epoch}. Stopping.")
            break

    return losses_history


def offline_generation_2D(
        param_kD_candidates: np.ndarray,
        active_ops: Dict[str, Dict[str, torch.Tensor]],
        data: Dict[str, Any],
        config: Dict[str, Any]
) -> Tuple[float, Optional[np.ndarray]]:
    num_active_neurons = active_ops['H']['out_full'].shape[1]
    if num_active_neurons == 0:
        logger.error("Offline generation called with no active neurons.")
        return -1.0, param_kD_candidates[0] if len(param_kD_candidates) > 0 else None

    largest_loss_val = -float('inf')
    best_kD_candidate = None

    device = data['xt_resid'].device
    gpt_cfg = config['gpt']

    logger.info(
        f"Offline Generation: Evaluating {len(param_kD_candidates)} candidate (k,D) pairs with {num_active_neurons} active neurons...")

    for idx, kD_cand in enumerate(param_kD_candidates):
        k_cand, D_cand = kD_cand[0], kD_cand[1]
        initial_coeffs = torch.zeros(num_active_neurons, device=device)

        optimizer = GradientDescentOptimizer2D(
            k_physical_cand=k_cand,
            D_physical_cand=D_cand,
            op_tensors=active_ops,
            data=data,
            config=config,
            lr_gpt=gpt_cfg['lr_gpt_offline'],
            epochs_gpt=gpt_cfg['epochs_gpt_offline']
        )

        final_coeffs, _ = optimizer.update(initial_coeffs)
        current_loss = optimizer.calculate_loss(final_coeffs.unsqueeze(1)).item()

        if np.isinf(current_loss) or np.isnan(current_loss):
            logger.warning(
                f"  Cand {idx + 1}/{len(param_kD_candidates)}: k={k_cand:.2e}, D={D_cand:.2e} -> resulted in NaN/Inf loss. Skipping.")
            continue

        if (idx + 1) % 20 == 0:
            logger.info(f"  ... evaluated {idx + 1}/{len(param_kD_candidates)} candidates.")

        if current_loss > largest_loss_val:
            largest_loss_val = current_loss
            best_kD_candidate = kD_cand
            logger.info(f"  >>> New Max Loss: {largest_loss_val:.4e} for (k={k_cand:.2e}, D={D_cand:.2e})")

    if best_kD_candidate is None:
        logger.error("Could not find a valid candidate with finite loss.")
        return -1.0, None

    return largest_loss_val, best_kD_candidate


def train_gpt_pinn_coupled_2D(config: Dict[str, Any], data: Dict[str, Any],
                              param_candidate_set: np.ndarray,
                              device: torch.device) -> Dict[str, Any]:
    t_global_start = time.time()
    gpt_cfg = config['gpt']
    num_neurons = gpt_cfg['num_neurons']

    neurons_kD_physical = np.zeros((num_neurons, 2), dtype=np.float32)
    param_remaining = param_candidate_set.copy()

    log_k_vals = np.log10(np.unique(param_remaining[:, 0]))
    log_d_vals = np.log10(np.unique(param_remaining[:, 1]))
    median_log_k = np.median(log_k_vals)
    median_log_d = np.median(log_d_vals)
    dist_sq = (np.log10(param_remaining[:, 0]) - median_log_k) ** 2 + (
            np.log10(param_remaining[:, 1]) - median_log_d) ** 2
    first_neuron_idx = np.argmin(dist_sq)
    neurons_kD_physical[0, :] = param_remaining[first_neuron_idx]

    sizes = data['sizes']
    pt_H = {'out_full': torch.zeros((sizes['resid'], num_neurons), device=device),
            'out_t_full': torch.zeros((sizes['resid'], num_neurons), device=device),
            'out_x_full': torch.zeros((sizes['resid'], num_neurons), device=device),
            'out_xx_full': torch.zeros((sizes['resid'], num_neurons), device=device),
            'out_IC': torch.zeros((sizes['ic'], num_neurons), device=device),
            'out_BC': torch.zeros((sizes['bc'], num_neurons), device=device),
            'out_test': torch.zeros((sizes['test'], num_neurons), device=device)}
    pt_c1 = {k: v.clone() for k, v in pt_H.items()}
    pt_c2 = {k: v.clone() for k, v in pt_H.items()}

    loss_history_offline = np.zeros(num_neurons + 1)
    trained_neuron_count = 0

    for i in range(num_neurons):
        current_k, current_D = neurons_kD_physical[i, 0], neurons_kD_physical[i, 1]

        idx_to_remove = np.where((param_remaining[:, 0] == current_k) & (param_remaining[:, 1] == current_D))[0]
        if len(idx_to_remove) > 0:
            param_remaining = np.delete(param_remaining, idx_to_remove[0], axis=0)

        logger.info(
            f"{print_sep}\n--- Training Neuron {i + 1}/{num_neurons}: (k={current_k:.2e}, D={current_D:.2e}) ---")
        pinn_neuron = NN_FlowAndTransport(config, k_physical=current_k, D_physical=current_D).to(device)
        pinn_neuron = torch.compile(pinn_neuron)  # <-- 添加此行
        pinn_train_flow_transport(pinn_neuron, data, config)

        from SC_precomp import inputs_flow_transport
        inputs_flow_transport(pinn_neuron, data, pt_H, pt_c1, pt_c2, i)
        trained_neuron_count += 1

        if i < num_neurons - 1:
            if len(param_remaining) == 0:
                logger.warning("No more candidates left for offline generation. Stopping.")
                break

            active_ops = {
                'H': {k: v[:, :i + 1] for k, v in pt_H.items()},
                'c1': {k: v[:, :i + 1] for k, v in pt_c1.items()},
                'c2': {k: v[:, :i + 1] for k, v in pt_c2.items()}
            }
            max_loss, next_kD = offline_generation_2D(param_remaining, active_ops, data, config)

            if next_kD is None:
                logger.error("Offline generation failed to select a next parameter. Stopping.")
                break

            loss_history_offline[i] = max_loss
            neurons_kD_physical[i + 1, :] = next_kD

    logger.info(f"{print_sep}\n--- Final System Loss Evaluation ---")
    t_final_eval_start = time.time()
    final_active_ops = {
        'H': {k: v[:, :trained_neuron_count] for k, v in pt_H.items()},
        'c1': {k: v[:, :trained_neuron_count] for k, v in pt_c1.items()},
        'c2': {k: v[:, :trained_neuron_count] for k, v in pt_c2.items()}
    }
    final_max_loss, _ = offline_generation_2D(param_candidate_set, final_active_ops, data, config)
    loss_history_offline[trained_neuron_count] = final_max_loss
    time_final_eval_min = (time.time() - t_final_eval_start) / 60.0

    total_training_time_hours = (time.time() - t_global_start) / 3600.0

    return {
        "neurons_kD_physical": neurons_kD_physical[:trained_neuron_count],
        "param_kD_train_remaining": param_remaining,
        "loss_history_offline_gen": loss_history_offline,
        "total_training_time_hours": total_training_time_hours,
        "precomputed_tensors_H": {k: v[:, :trained_neuron_count] for k, v in pt_H.items()},
        "precomputed_tensors_c1": {k: v[:, :trained_neuron_count] for k, v in pt_c1.items()},
        "precomputed_tensors_c2": {k: v[:, :trained_neuron_count] for k, v in pt_c2.items()},
        "trained_neuron_count": trained_neuron_count,
        "time_final_eval_min": time_final_eval_min
    }