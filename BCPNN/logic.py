import os
import torch
from torch import exp
from BCPNN.parameter import Parameter

def decode_AER_fanout(
    recv_AER_buffer: torch.Tensor,
    global_spike_slot: torch.Tensor,
    H_fanin_index: torch.Tensor, # shape (H, FAN_IN_H)
    H_fanin_binary: torch.Tensor, # shape (H, FAN_IN)
    P: Parameter):
    global_spike_slot.index_fill_(0, recv_AER_buffer, 1)
    torch.gather(global_spike_slot.view(-1, P.GLOBAL_FAN_IN_M),
                 0,
                 H_fanin_index.view(-1, 1).expand(-1, P.GLOBAL_FAN_IN_M),
                 out=H_fanin_binary.view(-1, P.GLOBAL_FAN_IN_M))
    global_spike_slot.fill_(0)

def weight_accumulate(
    H_fanin_binary: torch.Tensor, # (P.H, P.FAN_IN)
    epsc: torch.Tensor, # (P.H, P.M)
    wij: torch.Tensor, # (P.FAN_IN, P.H, P.M)
    P: Parameter,
):
    epsc *= (1 - P.kepscdt)

    selected_row = torch.where(torch.any(H_fanin_binary, dim=0))[0]
    epsc += torch.where(
        (H_fanin_binary.T).index_select(0, selected_row).unsqueeze(-1),
        wij.index_select(0, selected_row),
        0.).sum(dim=0)

def activate_hcus(
    epsc: torch.Tensor,
    dsup: torch.Tensor, # (H, M)
    wmask: torch.Tensor,
    lginp: torch.Tensor,
    bj: torch.Tensor,
    spike: torch.Tensor,
    P: Parameter,
):
    # increase dsup
    rand = torch.rand(2, P.H, P.M, device=P.device, dtype=P.dtype)
    wsup = bj + epsc
    sup = torch.where(wmask, P.wgain * wsup, P.igain * lginp) \
        + P.lgbias + rand[0]
    dsup += (sup-dsup) * P.kmdt

    # calculate the spike prosibility of each mcu according to dsup
    ## calculate the max dsup for all MCUs in each HCU (dim = 1).
    ## Max function return (max values, indices of the max values) in a tuple for the specified dimention.
    ## We only need the max values here.
    max_dsup = dsup.max(dim=1, keepdim=True)[0] # (H, 1)
    ## calculate the spike probability of each MCU
    p = (torch.where(max_dsup > 0., dsup - max_dsup, dsup) * P.wtagain).exp() # (H, M)
    ## sum up the probility for each HCU
    p_H_sum = p.sum(dim=1, keepdim=True) # (H, 1)
    ## normalize the spike probability if the sum > 1
    p = torch.where(p_H_sum > 1.0, p / p_H_sum, p) # (H, M)

    # generate the spike according to the spike probability
    torch.gt(p * P.maxfq * P.dt, rand[1], out=spike) # spike: (H, M)

def update_i(
    simstep: torch.Tensor,
    H_index: torch.Tensor,
    H_Fanin_index: torch.Tensor,
    pi: torch.Tensor,
    ei: torch.Tensor,
    zi: torch.Tensor,
    ti: torch.Tensor,
    P: Parameter,
) -> None:
    """update the pre-synaptic state"""
    """update row variable and change the epsc and the wij"""
    # update the pi ei and zi
    # choose pre-synaptic states
    pi_select = pi[H_Fanin_index, H_index]  # (spike_column, H)
    ei_select = ei[H_Fanin_index, H_index]  # (spike_column, H)
    zi_select = zi[H_Fanin_index, H_index]  # (spike_column, H)
    ti_select = ti[H_Fanin_index, H_index]  # (spike_column, H)
    # calculate the time
    pdt = simstep - ti_select
    # decay
    exp_zi = exp(-P.kzidt * pdt)
    exp_e = exp(-P.kedt * pdt)
    exp_p = exp(-P.kpdt * pdt)

    # update
    pi_select = pi_select * exp_p + P.aibi * zi_select * \
        (exp_zi - exp_p) + P.c * (ei_select - P.ai * zi_select) * (exp_e - exp_p)
    ei_select = ei_select * exp_e + P.ai * zi_select * (exp_zi - exp_e)
    zi_select = zi_select * exp_zi + P.kfti

    # write back
    pi[H_Fanin_index, H_index] = pi_select
    ei[H_Fanin_index, H_index] = ei_select
    zi[H_Fanin_index, H_index] = zi_select
    ti[H_Fanin_index, H_index] = simstep

# update row connection according to spikes
def update_row(
    simstep: torch.Tensor,
    H_index: torch.Tensor,
    H_Fanin_index: torch.Tensor,
    pi: torch.Tensor,
    pj: torch.Tensor,
    pij: torch.Tensor,
    eij: torch.Tensor,
    zi2: torch.Tensor,
    zj2: torch.Tensor,
    tij: torch.Tensor,
    wij: torch.Tensor,
    P: Parameter,
) -> None:
    # choose all row states
    pij_row = pij[H_Fanin_index, H_index, :]
    eij_row = eij[H_Fanin_index, H_index, :]
    zi2_row = zi2[H_Fanin_index, H_index, :]
    zj2_row = zj2[H_Fanin_index, H_index, :]
    tij_row = tij[H_Fanin_index, H_index, :]
    
    # calculate the time pass from last update
    pdt = simstep - tij_row
    # decay
    exp_zij = exp(-P.kzij * pdt)
    exp_p = exp(-P.kpdt * pdt)
    exp_e = exp(-P.kedt * pdt)
    exp_zi = exp(-P.kzidt * pdt)
    exp_zj = exp(-P.kzjdt * pdt)

    # update row state
    zij2 = zi2_row * zj2_row
    pij_row = pij_row * exp_p + P.aijbij * zij2 * \
        (exp_zij - exp_p) + P.c * (eij_row - P.aij * zij2) * (exp_e - exp_p)
    eij_row = eij_row * exp_e + P.aij * zij2 * (exp_zij - exp_e)
    zi2_row = zi2_row * exp_zi + P.kfti
    zj2_row = zj2_row * exp_zj

    # write back
    pij[H_Fanin_index, H_index, :] = pij_row
    eij[H_Fanin_index, H_index, :] = eij_row
    zi2[H_Fanin_index, H_index, :] = zi2_row
    zj2[H_Fanin_index, H_index, :] = zj2_row
    tij[H_Fanin_index, H_index, :] = simstep

    # update wij
    if (P.prn == 1.0):
        pi = pi[H_Fanin_index, H_index].unsqueeze(-1) + P.eps
        pij = pij_row + P.eps2  # (spike_column, H, M)
        pj = pj[H_index, :] + P.eps  # (1, H, M)
        wij[H_Fanin_index, H_index, :] = (pij / (pi * pj)).log()

# update j vector
def update_j(
    pj: torch.Tensor,
    ej: torch.Tensor,
    zj: torch.Tensor,
    spike: torch.Tensor,
    bj: torch.Tensor,
    P: Parameter,
):
    """update the population trace state and bias state if prn != 0"""
    pj += (ej-pj) * P.kpdt
    ej += (zj-ej) * P.kedt
    zj *= (1 - P.kzjdt)
    zj += spike * P.kftj
    if (P.prn == 1.0):
        bj[:] = P.bgain * torch.log(pj + P.eps)

# update column connection according to spikes
def update_col(
    simstep: torch.Tensor,
    sid: torch.Tensor,
    pij: torch.Tensor,
    eij: torch.Tensor,
    zi2: torch.Tensor,
    zj2: torch.Tensor,
    tij: torch.Tensor,
    P: Parameter,
) -> None:
    # calculate the time pass from last update
    tij_col = tij.view(P.FAN_IN, -1)[:, sid]
    pij_col = pij.view(P.FAN_IN, -1)[:, sid]
    eij_col = eij.view(P.FAN_IN, -1)[:, sid]
    zi2_col = zi2.view(P.FAN_IN, -1)[:, sid]
    zj2_col = zj2.view(P.FAN_IN, -1)[:, sid]
    pdt = simstep - tij_col
    pdt = torch.where(pdt > 0, pdt, 0)
    zij2 = zi2_col * zj2_col

    # decay
    exp_e = exp(-P.kedt * pdt)
    exp_p = exp(-P.kpdt * pdt)
    exp_zij = exp(-P.kzij * pdt)
    exp_zi = exp(-P.kzidt * pdt)
    exp_zj = exp(-P.kzjdt * pdt)

    # new state
    pij_new = pij_col * exp_p + P.aijbij * zij2 * \
        (exp_zij - exp_p) + P.c * (eij_col - P.aij * zij2) * (exp_e - exp_p)
    eij_new = eij_col * exp_e + P.aij * zij2 * (exp_zij - exp_e)
    zi2_new = zi2_col * exp_zi
    zj2_new = zj2_col * exp_zj + P.kftj

    # write back
    pij.view(P.FAN_IN, -1)[:, sid] = pij_new
    eij.view(P.FAN_IN, -1)[:, sid] = eij_new
    zi2.view(P.FAN_IN, -1)[:, sid] = zi2_new
    zj2.view(P.FAN_IN, -1)[:, sid] = zj2_new
    tij.view(P.FAN_IN, -1)[:, sid] = simstep

if os.getenv("JIT", "False") == "True":
    decode_AER_fanout = torch.jit.script(decode_AER_fanout)
    activate_hcus = torch.jit.script(activate_hcus)

    update_i = torch.jit.script(update_i)
    update_j = torch.jit.script(update_j)
    update_row = torch.jit.script(update_row)
    update_col = torch.jit.script(update_col)