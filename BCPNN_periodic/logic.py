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
    H_fanin_binary: torch.Tensor, # (H, FAN_IN)
    pi: torch.Tensor, # (P.FAN_IN, P.H)
    ei: torch.Tensor, # (P.FAN_IN, P.H)
    zi: torch.Tensor, # (P.FAN_IN, P.H)
    P: Parameter,
) -> None:
    """update the pre-synaptic state"""
    pi += (ei-pi) * P.kpdt
    ei += (zi-ei) * P.kedt
    zi *= (1 - P.kzidt)
    zi += H_fanin_binary.T * P.kfti

# update row connection according to spikes
def update_connection(
    pi: torch.Tensor, # (P.FAN_IN, P.H)
    pj: torch.Tensor, # (P.H, P.M)
    pij: torch.Tensor, # (P.FAN_IN, P.H, P.M)
    eij: torch.Tensor, # (P.FAN_IN, P.H, P.M)
    zi: torch.Tensor, # (P.FAN_IN, P.H)
    zj: torch.Tensor, # (P.H, P.M)
    wij: torch.Tensor,
    P: Parameter,
) -> None:
    # choose all row states
    pij += (eij - pij) * P.kpdt
    zizj = zi.T.unsqueeze(dim=2) * zj.unsqueeze(dim=1) # (P.H, P.FAN_IN, P.M)
    zizj = torch.permute(zizj, (1, 0, 2)) # (P.FAN_IN, P.H, P.M)
    eij += (zizj - eij) * P.kedt
    # update wij
    if (P.prn == 1.0):
        pi = pi + P.eps
        pij = pij + P.eps2  # (spike_column, H, M)
        pj = pj + P.eps  # (1, H, M)
        pipj = pi.T.unsqueeze(dim=2) * pj.unsqueeze(dim=1)  # (P.H, P.FAN_IN, P.M)
        pipj = torch.permute(pipj, (1, 0, 2))  # (P.FAN_IN, P.H, P.M)
        wij[:] = (pij / (pipj)).log()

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

if os.getenv("JIT", "False") == "True":
    decode_AER_fanout = torch.jit.script(decode_AER_fanout)
    activate_hcus = torch.jit.script(activate_hcus)

    update_i = torch.jit.script(update_i)
    update_j = torch.jit.script(update_j)
    update_connection = torch.jit.script(update_connection)
