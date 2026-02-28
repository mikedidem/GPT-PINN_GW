import torch
import logging
from typing import Dict, Any, Tuple, List

logger = logging.getLogger(__name__)

class GradientDescentOptimizer2D:
    def __init__(self, k_physical_cand: float, D_physical_cand: float,
                 op_tensors: Dict[str, Dict[str, torch.Tensor]],
                 data: Dict[str, Any], config: Dict[str, Any],
                 lr_gpt: float, epochs_gpt: int):

        self.op_H = op_tensors['H']
        self.op_c1 = op_tensors['c1']
        self.op_c2 = op_tensors['c2']
        self.data = data
        self.config = config
        self.lr_gpt = lr_gpt
        self.epochs_gpt = epochs_gpt
        self.device = data['xt_resid'].device

        self._pre_calculate_normalized_params(k_physical_cand, D_physical_cand)
        self._pre_combine_pde_operators()

    def _pre_calculate_normalized_params(self, k_phys, D_phys):
        self.phy_s_cfg = self.config['physical_seepage']
        self.phy_c_cfg = self.config['physical_coupled']
        Ss = self.phy_s_cfg['rho_f'] * self.phy_s_cfg['g'] * (
                    self.phy_s_cfg['alpha_compressibility'] + self.phy_s_cfg['porosity_n'] * self.phy_s_cfg[
                'beta_compressibility'])
        self.K_physical = (k_phys * self.phy_s_cfg['rho_f'] * self.phy_s_cfg['g']) / self.phy_s_cfg['mu']
        T_char_s = self.phy_s_cfg['T_char_days'] * 24 * 3600
        self.K_prime = (self.K_physical * T_char_s) / (Ss * self.phy_s_cfg['L_char'] ** 2)
        self.R1 = self.phy_c_cfg['R1']
        self.R2 = self.phy_c_cfg['R2']
        self.Da1_prime = self.phy_c_cfg['k1'] * self.phy_c_cfg['T_total']
        self.Da2_prime = self.phy_c_cfg['k2'] * self.phy_c_cfg['T_total']
        self.k1_coup_prime = self.phy_c_cfg['k1'] * self.phy_c_cfg['T_total'] * (
                    self.phy_c_cfg['C0_ref1'] / self.phy_c_cfg['C0_ref2'])
        self.D_prime_phys = D_phys * self.phy_c_cfg['T_total'] / (self.phy_c_cfg['L'] ** 2)

    def _pre_combine_pde_operators(self):
        self.res_op_H = self.op_H['out_t_full'] - self.K_prime * self.op_H['out_xx_full']
        porosity = self.phy_s_cfg.get('porosity_n', 0.3)
        v_prime_factor = (-self.K_physical / porosity) * (self.phy_s_cfg['H_char'] / self.phy_s_cfg['L_char']) * (
                    self.phy_c_cfg['T_total'] / self.phy_c_cfg['L'])
        self.v_prime_op = v_prime_factor * self.op_H['out_x_full']
        self.res_op_c1 = self.R1 * self.op_c1['out_t_full'] - self.D_prime_phys * self.op_c1[
            'out_xx_full'] + self.Da1_prime * self.op_c1['out_full']
        self.res_op_c2 = self.R2 * self.op_c2['out_t_full'] - self.D_prime_phys * self.op_c2[
            'out_xx_full'] + self.Da2_prime * self.op_c2['out_full'] - self.k1_coup_prime * self.op_c1['out_full']

    def calculate_loss(self, coeffs_reshaped: torch.Tensor) -> torch.Tensor:
        weights = self.config['pinn_coupled']['loss_weights']
        mse = torch.nn.MSELoss(reduction='mean')

        loss_r_H = mse(self.res_op_H @ coeffs_reshaped, self.data['f_hat'][:, 0:1])
        v_prime_field = self.v_prime_op @ coeffs_reshaped
        c1_x_field = self.op_c1['out_x_full'] @ coeffs_reshaped
        c2_x_field = self.op_c2['out_x_full'] @ coeffs_reshaped
        res_c1_pred = self.res_op_c1 @ coeffs_reshaped + v_prime_field * c1_x_field
        res_c2_pred = self.res_op_c2 @ coeffs_reshaped + v_prime_field * c2_x_field
        loss_r_c1 = mse(res_c1_pred, self.data['f_hat'][:, 1:2])
        loss_r_c2 = mse(res_c2_pred, self.data['f_hat'][:, 2:3])

        loss_ic_H = mse(self.op_H['out_IC'] @ coeffs_reshaped, self.data['IC_H'])
        loss_ic_c = mse(torch.hstack((self.op_c1['out_IC'] @ coeffs_reshaped, self.op_c2['out_IC'] @ coeffs_reshaped)),
                        self.data['IC_c'])
        loss_bc_H = mse(self.op_H['out_BC'] @ coeffs_reshaped, self.data['BC_H'])
        loss_bc_c = mse(torch.hstack((self.op_c1['out_BC'] @ coeffs_reshaped, self.op_c2['out_BC'] @ coeffs_reshaped)),
                        self.data['BC_c'])

        total_loss = (weights.get('r_H', 1.0) * loss_r_H +
                      weights.get('r_c1', 1.0) * loss_r_c1 +
                      weights.get('r_c2', 1.0) * loss_r_c2 +
                      weights.get('ic_H', 1.0) * loss_ic_H +
                      weights.get('ic_c', 1.0) * loss_ic_c +
                      weights.get('bc_H', 1.0) * loss_bc_H +
                      weights.get('bc_c', 1.0) * loss_bc_c)
        return total_loss

    def update(self, initial_coeffs: torch.Tensor, record_interval: int = 1) -> Tuple[torch.Tensor, List[float]]:
        coeffs = initial_coeffs.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([coeffs], lr=self.lr_gpt)

        loss_history = []
        for epoch in range(self.epochs_gpt):
            optimizer.zero_grad()
            loss = self.calculate_loss(coeffs.unsqueeze(1))
            if torch.isnan(loss):
                logger.warning(f"Epoch {epoch}: NaN loss in optimizer. Returning initial coeffs.")
                return initial_coeffs, loss_history

            if epoch % record_interval == 0 or epoch == self.epochs_gpt - 1:
                loss_history.append(loss.item())

            loss.backward()
            optimizer.step()

        return coeffs.detach(), loss_history