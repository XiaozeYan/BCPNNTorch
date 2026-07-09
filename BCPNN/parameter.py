import torch

@torch.jit.script
class Parameter:
    def __init__(self,
            H:int = 256,
            M:int = 100,
            num_of_pattern:int = 10,
            GLOBAL_FAN_IN_H:int = 256,
            GLOBAL_FAN_IN_M:int = 100,
            GLOBAL_INDEX_BIAS:int = 0,
            FAN_IN_H:int = 100,
            device:str = "cpu",
        ):
        self.H = H
        """number of hypercolumn units in this population"""
        self.M = M
        """number of minicolumn units per hypercolumn"""
        self.FAN_OUT_SLOT = self.H * self.M
        """number of fan-out of each hcu"""
        self.GLOBAL_FAN_IN_H = GLOBAL_FAN_IN_H
        """number of hypercolumn units in the whole network"""
        self.FAN_IN_H = FAN_IN_H
        """number of fan-in of each mcu"""
        self.GLOBAL_FAN_IN_M = GLOBAL_FAN_IN_M
        """number of minicolumn units in the whole network"""
        self.GLOBAL_INDEX_BIAS = GLOBAL_INDEX_BIAS
        """index bias of the global network"""
        self.FAN_IN = self.FAN_IN_H * self.GLOBAL_FAN_IN_M
        """number of fan-in of each mcu"""
        self.GLOBAL_FAN_IN_SLOT = self.GLOBAL_FAN_IN_H * self.GLOBAL_FAN_IN_M
        """number of fan-in of each hcu"""
        self.device = torch.device(device)
        """device of the model"""
        self.dtype = torch.float32
        """data type of the model"""
        self.time_step: int = 500
        """simulation cycle for each pattern (number of dt)"""
        self.num_of_pattern = num_of_pattern
        """number of patterns"""
        self.T = 2 * self.time_step * self.num_of_pattern
        """simulation timesteps"""
        self.do_jit = True
        """choose whether to do jit optimization"""
        self.dt: float = 0.001
        """
        simulation time resolution, unit: second
        defaulat: `dt:float= 0.001`
        """
        self.eps: float = 0.001
        """
        a small number to avoid log(0)
        defaulat: `eps:float= 0.001`
        """
        self.eps2: float = self.eps * self.eps
        """
        a small number to avoid log(0) for pij
        defaulat: `eps:float= 1e-6`
        """
        # simulation process defination
        """increment step of mask index after each pattern simulation is done"""
        self.prn: torch.Tensor = torch.tensor([1.0,], dtype=torch.float)
        """the learning rate, range from 0 to 1"""
        self.plasticity: float = 1.0
        """enable/disable the structural plasticity, it will not affect the initial connection establishment."""
        # parameters for network structure defination
        """fan in of each mcu"""
        self.tau_m: float = 0.01
        """
        time constant for membrance current (epsc)
        default: `tau_m:float = 0.01`
        """
        self.wtagain: float = 1.0
        """
        gain of soft winner-take-all (WTA)
        defaulat: `wtagain:float = 1.0`
        """
        self.maxfq: float = 100
        """
        maximum firing frequency
        defaulat: `maxfq:float = 100`
        """
        self.igain: float = 1.0
        """
        gain of injected current (stimulus)
        default: `igain:float=1.0`
        """
        self.lgbias: float = 0.0
        """
        bias of injected current (stimulus)
        default: `lgbias:float=0.0`
        """
        self.snoise: float = 0.0
        """
        normal distributed noise
        default: `snoise:float = 0.0`
        """
        self.adgain: float = 0.0
        """
        adaptation gain
        default: `adgain:float = 0.0`
        """
        self.tau_a: float = 0.05
        """
        time constant of adaptation
        defaulat: `tau_a:float = 0.05`
        """
        # parameters for projection
        self.tau_zi = 0.005000
        """
        time constant of zj, zj2 traces. tauzi, tauzj, taue and taup should be different.
        default: `tau_zi = 0.005000`
        """
        self.tau_zj = 0.005001
        """
        time constant of zj, zj2 traces. tauzi, tauzj, taue and taup should be different.
        default: `tau_zi = 0.005001`
        """
        self.tau_e = 0.0050002
        """
        time constant of e-traces. tauzi, tauzj, taue and taup should be different.
        default: `tau_e = 0.0050002`
        """
        self.tau_p = self.T / 2000 + 1
        """
        time condition of p-traces. tauzi, tauzj, taue and taup should be different.
        default: `tau_p = 10.0`
        """
        self.maxfq = self.maxfq
        """
        maximum firing frequency, default: `maxfq = 100`
        """
        self.wgain: float = 1.0
        """
        weight gain for wij, default: `wgain:float = 1.0`
        """
        self.bgain = 1.0
        """
        bias gain for bj, default: `bgain:float = 1.0`
        """
        self.tau_epsc: float = 0.05
        """
        time constant of epsc. By default tauepsc=tauzi  default: `tau_epsc:float=0.05`
        """

        self.kzidt = self.dt / self.tau_zi
        """
        `kedt = dt / tau_e` default: `kpdt = 0.20000`
        """
        self.kzjdt = self.dt / self.tau_zj
        """
        `kedt = dt / tau_e` default: `kpdt = 0.19996`
        """
        self.kedt = self.dt / self.tau_e
        """
        `kedt = dt / tau_e` default: `kpdt = 0.199992`
        """
        self.kpdt = self.dt / self.tau_p
        """
        `kpdt = dt / tau_p`
        default: `kpdt = 0.0001`
        """
        self.kepscdt: float = self.dt / self.tau_epsc
        """
        kepscdt = dt / tau_epsc
        default: `kmdt:float = 0.02`
        """
        self.kmdt: float = self.dt / self.tau_m
        """
        kmdt = dt / tau_m
        default: `kmdt:float = 0.1`
        """

        self.kfti: float = 1 / (self.maxfq * self.tau_zi)
        """
        the increasement of zi each time i receive a spike
        `kfti:float = 1 / (maxfq * tau_zi)`
        default: `kmdt:float = 2.0000`
        """
        self.kftj: float = 1 / (self.maxfq * self.tau_zj)
        """
        the increasement of zj each time j receive a spike
        `kftj:float = 1 / (maxfq * tau_zj)`
        default: `kmdt:float = 1.9996`
        """
        # assistance variables
        self.ai = self.kedt / (self.kedt - self.kzidt)
        self.bi = self.kpdt / (self.kpdt - self.kzidt)
        self.aibi = self.ai * self.bi
        self.c = self.kpdt / (self.kpdt - self.kedt)
        self.kzij = self.kzidt + self.kzjdt
        self.aij = self.kedt / (self.kedt - self.kzij)
        self.bij = self.kpdt / (self.kpdt - self.kzij)
        self.aijbij = self.aij * self.bij