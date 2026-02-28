import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple


class NN_FlowAndTransport(nn.Module):
    def __init__(self, config: Dict[str, Any], k_physical: float, D_physical: float):
        super().__init__()

        self.config = config
        self.pinn_cfg = config['pinn_coupled']
        self.phy_s_cfg = config['physical_seepage']
        self.phy_c_cfg = config['physical_coupled']

        self.k_physical = k_physical
        self.D_physical = D_physical

        self.flow_net = self._create_sub_network(self.pinn_cfg['layers_flow'])
        self.transport_net = self._create_sub_network(self.pinn_cfg['layers_transport'])

        self._pre_calculate_normalized_params()
        self.mse_loss_fn = nn.MSELoss(reduction='mean')
        self.apply(self._init_weights)

    def _create_sub_network(self, layers: List[int]) -> nn.Module:
        layer_list = []
        activation = nn.SiLU()
        for i in range(len(layers) - 2):
            layer_list.append(nn.Linear(layers[i], layers[i + 1]))
            layer_list.append(activation)
        layer_list.append(nn.Linear(layers[-2], layers[-1]))
        return nn.Sequential(*layer_list)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def _pre_calculate_normalized_params(self):
        Ss = self.phy_s_cfg['rho_f'] * self.phy_s_cfg['g'] * (
                    self.phy_s_cfg['alpha_compressibility'] + self.phy_s_cfg['porosity_n'] * self.phy_s_cfg[
                'beta_compressibility'])
        self.K_physical = (self.k_physical * self.phy_s_cfg['rho_f'] * self.phy_s_cfg['g']) / self.phy_s_cfg['mu']
        T_char_s = self.phy_s_cfg['T_char_days'] * 24 * 3600
        self.K_prime = (self.K_physical * T_char_s) / (Ss * self.phy_s_cfg['L_char'] ** 2)

        self.R1 = self.phy_c_cfg['R1']
        self.R2 = self.phy_c_cfg['R2']
        self.Da1_prime = self.phy_c_cfg['k1'] * self.phy_c_cfg['T_total']
        self.Da2_prime = self.phy_c_cfg['k2'] * self.phy_c_cfg['T_total']
        self.k1_coup_prime = self.phy_c_cfg['k1'] * self.phy_c_cfg['T_total'] * (
                    self.phy_c_cfg['C0_ref1'] / self.phy_c_cfg['C0_ref2'])
        self.D_prime_phys = self.D_physical * self.phy_c_cfg['T_total'] / (self.phy_c_cfg['L'] ** 2)

    def forward(self, xt_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H_norm = self.flow_net(xt_norm)
        C_norm = self.transport_net(xt_norm)
        return H_norm, C_norm

    def get_derivatives(self, xt_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
        xt_norm.requires_grad_(True)
        H_norm, C_norm = self.forward(xt_norm)
        c1_norm, c2_norm = C_norm[:, 0:1], C_norm[:, 1:2]

        grad_H = torch.autograd.grad(H_norm, xt_norm, torch.ones_like(H_norm), create_graph=True)[0]
        H_x, H_t = grad_H[:, 0:1], grad_H[:, 1:2]
        H_xx = torch.autograd.grad(H_x, xt_norm, torch.ones_like(H_x), create_graph=True)[0][:, 0:1]

        grad_c1 = torch.autograd.grad(c1_norm, xt_norm, torch.ones_like(c1_norm), create_graph=True)[0]
        c1_x, c1_t = grad_c1[:, 0:1], grad_c1[:, 1:2]
        c1_xx = torch.autograd.grad(c1_x, xt_norm, torch.ones_like(c1_x), create_graph=True)[0][:, 0:1]

        grad_c2 = torch.autograd.grad(c2_norm, xt_norm, torch.ones_like(c2_norm), create_graph=True)[0]
        c2_x, c2_t = grad_c2[:, 0:1], grad_c2[:, 1:2]
        c2_xx = torch.autograd.grad(c2_x, xt_norm, torch.ones_like(c2_x), create_graph=True)[0][:, 0:1]

        return {
            'H': H_norm, 'H_t': H_t, 'H_x': H_x, 'H_xx': H_xx,
            'c1': c1_norm, 'c1_t': c1_t, 'c1_x': c1_x, 'c1_xx': c1_xx,
            'c2': c2_norm, 'c2_t': c2_t, 'c2_x': c2_x, 'c2_xx': c2_xx
        }

    def loss(self, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        weights = self.pinn_cfg['loss_weights']
        derivs = self.get_derivatives(data['xt_resid'])
        res_H = derivs['H_t'] - self.K_prime * derivs['H_xx']
        loss_r_H = self.mse_loss_fn(res_H, data['f_hat'][:, 0:1])
        v_darcy_physical = -self.K_physical * (self.phy_s_cfg['H_char'] / self.phy_s_cfg['L_char']) * derivs['H_x']
        porosity = self.phy_s_cfg.get('porosity_n', 0.3)
        v_pore_physical = v_darcy_physical / porosity
        v_prime_field = v_pore_physical * self.phy_c_cfg['T_total'] / self.phy_c_cfg['L']
        res_c1 = self.R1 * derivs['c1_t'] - self.D_prime_phys * derivs['c1_xx'] + v_prime_field * derivs[
            'c1_x'] + self.Da1_prime * derivs['c1']
        loss_r_c1 = self.mse_loss_fn(res_c1, data['f_hat'][:, 1:2])
        res_c2 = self.R2 * derivs['c2_t'] - self.D_prime_phys * derivs['c2_xx'] + v_prime_field * derivs[
            'c2_x'] + self.Da2_prime * derivs['c2'] - self.k1_coup_prime * derivs['c1']
        loss_r_c2 = self.mse_loss_fn(res_c2, data['f_hat'][:, 2:3])
        H_pred_ic, C_pred_ic = self.forward(data['IC_xt'])
        H_pred_bc, C_pred_bc = self.forward(data['BC_xt'])
        loss_ic_H = self.mse_loss_fn(H_pred_ic, data['IC_H'])
        loss_ic_c = self.mse_loss_fn(C_pred_ic, data['IC_c'])
        loss_bc_H = self.mse_loss_fn(H_pred_bc, data['BC_H'])
        loss_bc_c = self.mse_loss_fn(C_pred_bc, data['BC_c'])
        total_loss = (weights.get('r_H', 1.0) * loss_r_H +
                      weights.get('r_c1', 1.0) * loss_r_c1 +
                      weights.get('r_c2', 1.0) * loss_r_c2 +
                      weights.get('ic_H', 1.0) * loss_ic_H +
                      weights.get('ic_c', 1.0) * loss_ic_c +
                      weights.get('bc_H', 1.0) * loss_bc_H +
                      weights.get('bc_c', 1.0) * loss_bc_c)

        return (total_loss, loss_r_H, loss_r_c1, loss_r_c2, loss_ic_H, loss_ic_c, loss_bc_H, loss_bc_c)