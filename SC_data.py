import torch
import logging
from typing import Dict, Any
import numpy as np
logger = logging.getLogger(__name__)

def generate_residual_data(domain: Dict, N_per_dim: int, dev: torch.device, num_outputs: int = 1):
    x_r = torch.linspace(domain['Xi'], domain['Xf'], N_per_dim, device=dev)
    t_r = torch.linspace(domain['Ti'], domain['Tf'], N_per_dim, device=dev)
    grid_x, grid_t = torch.meshgrid(x_r, t_r, indexing='ij')
    xt_resid = torch.hstack((grid_x.flatten().unsqueeze(1), grid_t.flatten().unsqueeze(1)))
    f_hat = torch.zeros((xt_resid.shape[0], num_outputs), device=dev)
    return xt_resid, f_hat

def generate_points_on_boundary(domain: Dict, N: int, dev: torch.device, boundary: str):
    if boundary == 't_start':
        x = torch.linspace(domain['Xi'], domain['Xf'], N, device=dev).unsqueeze(1)
        t = torch.full_like(x, domain['Ti'])
        return torch.hstack((x, t))
    elif boundary == 'x_start':
        t = torch.linspace(domain['Ti'], domain['Tf'], N, device=dev).unsqueeze(1)
        x = torch.full_like(t, domain['Xi'])
        return torch.hstack((x, t))
    elif boundary == 'x_end':
        t = torch.linspace(domain['Ti'], domain['Tf'], N, device=dev).unsqueeze(1)
        x = torch.full_like(t, domain['Xf'])
        return torch.hstack((x, t))

def boundary_conditions_normalized_seepage(t_norm, x_norm_val, cfg):

    H_char = cfg.get('H_char', 12.0)
    T_char = cfg.get('T_char_days', 100.0)

    if abs(x_norm_val - 0.0) < 1e-6:
        base = cfg.get('bc_H_left_base', 11.0)
        amp = cfg.get('bc_H_left_amplitude', 1.0)
        period = cfg.get('bc_H_left_period_days', T_char)
        t_physical = t_norm * T_char
        H_b_tensor = base + amp * torch.sin(2 * np.pi * t_physical / period)
    else:
        const_val = cfg.get('bc_H_right_const', 10.0)
        H_b_tensor = torch.full_like(t_norm, const_val)

    return H_b_tensor / H_char if H_char != 0 else torch.zeros_like(t_norm)

def initial_conditions_normalized_seepage(x_norm, cfg):
    H_char = cfg.get('H_char', 11.0)
    x_phys = x_norm * cfg.get('L_char', 100.0)
    H_phys = cfg.get('ic_H_A', 11.0) - cfg.get('ic_H_B', 0.01) * x_phys
    return H_phys / H_char if H_char != 0 else torch.zeros_like(x_norm)

def boundary_conditions_normalized_coupled(t_norm, x_norm_val, component):
    return torch.zeros_like(t_norm)

def initial_conditions_normalized_coupled(x_norm, cfg, component):
    if component == 0:
        x_phys = x_norm * cfg.get('L', 100.0)
        C0_ref1 = cfg.get('C0_ref1', 1.0)
        c1_phys = cfg.get('ic_a', 80.0) * x_phys * torch.exp(-cfg.get('ic_b', 0.1) * x_phys)
        return c1_phys / C0_ref1 if C0_ref1 != 0 else torch.zeros_like(x_norm)
    return torch.zeros_like(x_norm)

def load_or_generate_data_coupled(config: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    phy_s_cfg = config['physical_seepage']
    phy_c_cfg = config['physical_coupled']
    sampling_cfg = config['sampling']
    domain_cfg = config['domain']

    logger.info(f"Generating residual data: Grid size Nc={sampling_cfg['Nc_residual']}, PDE Count=3...")
    xt_resid, f_hat_3_cols = generate_residual_data(domain_cfg, sampling_cfg['Nc_residual'], device, num_outputs=3)

    logger.info(f"Generating IC/BC data (Coupled): IC_pts={sampling_cfg['IC_pts']}, BC_pts={sampling_cfg['BC_pts']}...")
    IC_xt = generate_points_on_boundary(domain_cfg, sampling_cfg['IC_pts'], device, boundary='t_start')
    IC_H = initial_conditions_normalized_seepage(IC_xt[:, 0:1], phy_s_cfg)
    IC_c1 = initial_conditions_normalized_coupled(IC_xt[:, 0:1], phy_c_cfg, 0)
    IC_c2 = initial_conditions_normalized_coupled(IC_xt[:, 0:1], phy_c_cfg, 1)
    IC_c = torch.hstack((IC_c1, IC_c2))

    BC_xt_left = generate_points_on_boundary(domain_cfg, sampling_cfg['BC_pts'], device, boundary='x_start')
    BC_xt_right = generate_points_on_boundary(domain_cfg, sampling_cfg['BC_pts'], device, boundary='x_end')
    BC_xt = torch.vstack((BC_xt_left, BC_xt_right))

    BC_H_left = boundary_conditions_normalized_seepage(BC_xt_left[:, 1:2], domain_cfg['Xi'], phy_s_cfg)
    BC_H_right = boundary_conditions_normalized_seepage(BC_xt_right[:, 1:2], domain_cfg['Xf'], phy_s_cfg)
    BC_H = torch.vstack((BC_H_left, BC_H_right))

    BC_c1_left = boundary_conditions_normalized_coupled(BC_xt_left[:, 1:2], domain_cfg['Xi'], 0)
    BC_c1_right = boundary_conditions_normalized_coupled(BC_xt_right[:, 1:2], domain_cfg['Xf'], 0)
    BC_c2_left = boundary_conditions_normalized_coupled(BC_xt_left[:, 1:2], domain_cfg['Xi'], 1)
    BC_c2_right = boundary_conditions_normalized_coupled(BC_xt_right[:, 1:2], domain_cfg['Xf'], 1)
    BC_c = torch.hstack((torch.vstack((BC_c1_left, BC_c1_right)), torch.vstack((BC_c2_left, BC_c2_right))))

    logger.info(f"Generating test data: Grid size N_test={sampling_cfg['N_test']}...")
    xt_test = generate_residual_data(domain_cfg, sampling_cfg['N_test'], device, num_outputs=1)[0]

    data_summary = {
        'xt_resid': xt_resid, 'f_hat': f_hat_3_cols,
        'IC_xt': IC_xt, 'IC_H': IC_H, 'IC_c': IC_c,
        'BC_xt': BC_xt, 'BC_H': BC_H, 'BC_c': BC_c,
        'xt_test': xt_test,
        'sizes': {
            'resid': xt_resid.shape[0], 'ic': IC_xt.shape[0],
            'bc': BC_xt.shape[0], 'test': xt_test.shape[0]
        }
    }
    logger.info(
        f"Data preparation complete: Residual pts={data_summary['sizes']['resid']}, Test pts={data_summary['sizes']['test']}, IC pts={data_summary['sizes']['ic']}, BC pts={data_summary['sizes']['bc']}")
    return data_summary