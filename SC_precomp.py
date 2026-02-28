import torch
from typing import Dict
from SC_models import NN_FlowAndTransport
import logging

logger = logging.getLogger(__name__)

def inputs_flow_transport(
        PINN_model: NN_FlowAndTransport,
        data: Dict[str, torch.Tensor],
        pt_H: Dict[str, torch.Tensor],
        pt_c1: Dict[str, torch.Tensor],
        pt_c2: Dict[str, torch.Tensor],
        neuron_idx: int
):

    PINN_model.eval()
    device = next(PINN_model.parameters()).device

    xt_resid_grad = data['xt_resid'].to(device)
    if not xt_resid_grad.requires_grad:
        xt_resid_grad.requires_grad_(True)

    derivs = PINN_model.get_derivatives(xt_resid_grad)

    pt_H['out_full'][:, neuron_idx] = derivs['H'].squeeze().detach()
    pt_H['out_t_full'][:, neuron_idx] = derivs['H_t'].squeeze().detach()
    pt_H['out_x_full'][:, neuron_idx] = derivs['H_x'].squeeze().detach()
    pt_H['out_xx_full'][:, neuron_idx] = derivs['H_xx'].squeeze().detach()

    pt_c1['out_full'][:, neuron_idx] = derivs['c1'].squeeze().detach()
    pt_c1['out_t_full'][:, neuron_idx] = derivs['c1_t'].squeeze().detach()
    pt_c1['out_x_full'][:, neuron_idx] = derivs['c1_x'].squeeze().detach()
    pt_c1['out_xx_full'][:, neuron_idx] = derivs['c1_xx'].squeeze().detach()

    pt_c2['out_full'][:, neuron_idx] = derivs['c2'].squeeze().detach()
    pt_c2['out_t_full'][:, neuron_idx] = derivs['c2_t'].squeeze().detach()
    pt_c2['out_x_full'][:, neuron_idx] = derivs['c2_x'].squeeze().detach()
    pt_c2['out_xx_full'][:, neuron_idx] = derivs['c2_xx'].squeeze().detach()

    with torch.no_grad():
        H_ic, C_ic = PINN_model(data['IC_xt'].to(device))
        pt_H['out_IC'][:, neuron_idx] = H_ic.squeeze()
        pt_c1['out_IC'][:, neuron_idx] = C_ic[:, 0].squeeze()
        pt_c2['out_IC'][:, neuron_idx] = C_ic[:, 1].squeeze()

        H_bc, C_bc = PINN_model(data['BC_xt'].to(device))
        pt_H['out_BC'][:, neuron_idx] = H_bc.squeeze()
        pt_c1['out_BC'][:, neuron_idx] = C_bc[:, 0].squeeze()
        pt_c2['out_BC'][:, neuron_idx] = C_bc[:, 1].squeeze()

        H_test, C_test = PINN_model(data['xt_test'].to(device))
        pt_H['out_test'][:, neuron_idx] = H_test.squeeze()
        pt_c1['out_test'][:, neuron_idx] = C_test[:, 0].squeeze()
        pt_c2['out_test'][:, neuron_idx] = C_test[:, 1].squeeze()