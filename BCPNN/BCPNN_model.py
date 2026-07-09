import torch

from BCPNN.parameter import Parameter
from BCPNN.logic import decode_AER_fanout, weight_accumulate, activate_hcus
from BCPNN.logic import update_i, update_j, update_row, update_col

def decode_weight_accumulate_activation(
    learning: bool,
    recv_AER_buffer: torch.Tensor,
    global_spike_slot: torch.Tensor,
    H_fanin_index: torch.Tensor,
    H_fanin_binary: torch.Tensor,
    epsc: torch.Tensor,
    dsup: torch.Tensor,
    wij: torch.Tensor,
    wmask: torch.Tensor,
    lginp: torch.Tensor,
    bj: torch.Tensor,
    spike: torch.Tensor,
    P: Parameter,
    ):
    decode_AER_fanout(
        recv_AER_buffer=recv_AER_buffer,
        global_spike_slot=global_spike_slot,
        H_fanin_index=H_fanin_index,
        H_fanin_binary=H_fanin_binary,
        P=P)
    if not learning:
        weight_accumulate(
            H_fanin_binary=H_fanin_binary,
            epsc=epsc,
            wij=wij,
            P=P)
    activate_hcus(
            epsc=epsc,
            dsup=dsup,
            wmask=wmask,
            lginp=lginp,
            bj=bj, 
            spike=spike,
            P=P)
    return torch.where(spike.view(-1))[0]
        
def update_i_row_j_col(
    simstep: torch.Tensor,
    pi: torch.Tensor,
    ei: torch.Tensor,
    zi: torch.Tensor,
    ti: torch.Tensor,
    pj: torch.Tensor,
    ej: torch.Tensor,
    zj: torch.Tensor,
    bj: torch.Tensor,
    spike: torch.Tensor,
    H_fanin_binary: torch.Tensor,
    send_AER_buffer: torch.Tensor,
    pij: torch.Tensor,
    eij: torch.Tensor,
    zi2: torch.Tensor,
    zj2: torch.Tensor,
    tij: torch.Tensor,
    wij: torch.Tensor,
    P: Parameter     
):
    H_index, H_Fanin_index = torch.where(H_fanin_binary)

    update_i(
        simstep=simstep,
        H_index=H_index,
        H_Fanin_index=H_Fanin_index,
        pi=pi,
        ei=ei,
        zi=zi,
        ti=ti,
        P=P)
    update_row(
        simstep=simstep, 
        H_index=H_index,
        H_Fanin_index=H_Fanin_index,
        pi=pi,
        pj=pj,
        pij=pij,
        eij=eij,
        zi2=zi2,
        zj2=zj2,
        tij=tij,
        wij=wij,
        P=P)
    update_j(
        pj=pj,
        ej=ej,
        zj=zj,
        spike=spike,
        bj=bj,
        P=P)
    update_col(
        simstep=simstep,
        sid=send_AER_buffer,
        pij=pij,
        eij=eij,
        zi2=zi2,
        zj2=zj2,
        tij=tij,
        P=P)

class BCPNN:
    def __init__(self,
                 P: Parameter, 
                 H_fanin_index: torch.Tensor, 
                 pattern: torch.Tensor, 
                 mask: torch.Tensor, 
                 ):
        self.P = P
        # presynaptic trace  
        self.ti = torch.zeros(P.FAN_IN, P.H, device=P.device, dtype=torch.int32)
        self.zi = torch.zeros(P.FAN_IN, P.H, device=P.device, dtype=P.dtype)
        self.ei = torch.zeros(P.FAN_IN, P.H, device=P.device, dtype=P.dtype)
        self.pi = torch.full((P.FAN_IN, P.H), 0.01, device=P.device, dtype=P.dtype)

        # postynaptic trace
        self.zj = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.ej = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.pj = torch.full((P.H, P.M), 0.01, device=P.device, dtype=P.dtype)

        # connection
        self.tij = torch.zeros(P.FAN_IN, P.H, P.M, device=P.device, dtype=torch.int32)
        self.zi2 = torch.zeros(P.FAN_IN, P.H, P.M, device=P.device, dtype=P.dtype)
        self.zj2 = torch.zeros(P.FAN_IN, P.H, P.M, device=P.device, dtype=P.dtype)
        self.eij = torch.full((P.FAN_IN, P.H, P.M), 0.001, device=P.device, dtype=P.dtype)
        self.pij = torch.full((P.FAN_IN, P.H, P.M), 0.0001, device=P.device, dtype=P.dtype)
        self.wij = torch.full((P.FAN_IN, P.H, P.M), 0.001, device=P.device, dtype=P.dtype)

        # MCU
        self.epsc = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.dsup = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.wmask = torch.zeros(P.H, P.M, device=P.device, dtype=torch.bool)
        self.bj = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.lginp = torch.zeros(P.H, P.M, device=P.device, dtype=P.dtype)
        self.spike = torch.zeros(P.H, P.M, device=P.device, dtype=torch.bool)

        # global spike
        self.recv_AER_buffer = torch.zeros(0, dtype=torch.int64, device=P.device)
        self.global_spike_slot = torch.zeros(P.GLOBAL_FAN_IN_SLOT, dtype=torch.bool, device=P.device)
        # presynaptic spike
        self.H_fanin_binary = torch.zeros(P.H, P.FAN_IN, dtype=torch.bool, device=P.device)
        # postsynaptic spike
        self.send_AER_buffer_device: torch.Tensor = None

        # router
        self.H_fanin_index = H_fanin_index.to(torch.long).to(P.device)

        # manager
        self.counter = torch.zeros(P.H, P.M, device=P.device, dtype=torch.int32)
        ## assistant tensor
        self.H_mask_tensor = mask.to(P.device)

        ## pattern
        self.pattern = pattern.to(torch.long).to(P.device)
        self.pattern_index = 0
        self.eye = torch.eye(P.M, device=P.device)
        self.lginp.copy_((self.eye[self.pattern[self.pattern_index]] + self.P.eps).log())
        ## recall count
        self.full_recall_num = 0

        ## 
        self.tensor_t = torch.tensor(0, dtype=torch.int32, device=P.device)

    def recv_AER(self):
        pass

    def send_AER(self):
        self.recv_AER_buffer = self.send_AER_buffer_device

    def run(self, t, learning:bool, verbose=False):
        tensor_t = self.tensor_t
        tensor_t.fill_(t)

        self.recv_AER()
        self.send_AER_buffer_device = decode_weight_accumulate_activation(
                            learning=learning,
                            recv_AER_buffer=self.recv_AER_buffer,
                            global_spike_slot=self.global_spike_slot,
                            H_fanin_index=self.H_fanin_index,
                            H_fanin_binary=self.H_fanin_binary,
                            epsc=self.epsc,
                            dsup=self.dsup,
                            wij=self.wij,
                            wmask=self.wmask,
                            lginp=self.lginp,
                            bj=self.bj,
                            spike=self.spike,
                            P=self.P)
        self.send_AER()
        if learning:
            update_i_row_j_col(
                simstep=tensor_t,
                pi=self.pi,
                ei=self.ei,
                zi=self.zi,
                ti=self.ti,
                pj=self.pj,
                ej=self.ej,
                zj=self.zj,
                bj=self.bj,
                spike=self.spike,
                H_fanin_binary=self.H_fanin_binary,
                send_AER_buffer=self.send_AER_buffer_device,
                pij=self.pij,
                eij=self.eij,
                zi2=self.zi2,
                zj2=self.zj2,
                tij=self.tij,
                wij=self.wij,
                P=self.P
            )