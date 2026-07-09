import argparse
import os
import sys
import json
import time
import torch
import numpy as np
from utils.fanin_reorder import fanin_reorder, RAC
from BCPNN.parameter import Parameter

# usage
# python launch.py --config_dir="./exp1"

if __name__ == '__main__':
    # set the random seed
    torch.manual_seed(0)
    np.random.seed(0)

    parser = argparse.ArgumentParser(description='Launch BCPNN')
    # acquire the config path for the experiment
    parser.add_argument('--config_dir', type=str, default='config', help='config dir')
    parser.add_argument("--periodic", action='store_true', default=False)
    args = parser.parse_args()
    config_dir: str = args.config_dir

    assert os.path.isdir(config_dir), 'config_dir is not a directory'
    config_file_dir = os.path.join(config_dir, 'launch_config.json')
    assert os.path.isfile(config_file_dir), 'launch_config.json is not a file'
    with open(config_file_dir, 'r') as f:
        launch_config = json.load(f)

    # create log file and redirect stdout and stderr to it
    log_path = os.path.join(config_dir, 'log.txt')
    log_file = open(log_path, 'w')
    os.dup2(log_file.fileno(), sys.stdout.fileno())
    os.dup2(log_file.fileno(), sys.stderr.fileno())

    print('config_dir:', config_dir)
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

    # check and load launch config
    launch_config_keys = ['jit', 'reorder']
    print(launch_config)
    if not all([key in launch_config for key in launch_config_keys]):
        print('launch_config.json keys error', file=sys.stderr)
        exit(1)
    jit = launch_config["jit"]
    reorder = launch_config["reorder"]

    # check and load network parameter
    parameter_file_dir = os.path.join(config_dir, 'network_parameter.json')
    if not os.path.exists(parameter_file_dir):
        print('parameter.json not found', file=sys.stderr)
        exit(1)
    parameter_keys = ['H', 'M', 'num_of_pattern', 'GLOBAL_FAN_IN_H', 'GLOBAL_FAN_IN_M', 'FAN_IN_H', 'device']
    with open(parameter_file_dir, 'r') as f:  
        parameter = json.load(f)
        print(parameter)
        if not all([key in parameter for key in parameter_keys]):
            print('parameter.json keys error', file=sys.stderr)
            exit(1)
    P = Parameter(**parameter)

    # load patterns for learning
    if not os.path.exists(os.path.join(config_dir, 'Patterns.pth')):
        print('Patterns.pth not found')
        print('Generate Patterns.pth according to Parameter.py')
        # randomly generate a Patterns
        Patterns = torch.randint(0, P.M, (P.num_of_pattern, P.H))
    else:
        # check Patterns.pth
        Patterns = torch.load(config_dir + '/Patterns.pth')
        print(Patterns.shape)
        assert Patterns.shape == (P.num_of_pattern, P.H), 'Patterns.pth shape error, the shape should be {}'.format((P.num_of_pattern, P.H))

    # load mask during recalling
    if not os.path.exists(config_dir + '/mask.txt'):
        print('mask.txt not found')
        print('Generate mask.txt according to Parameter.py')
        mask = torch.zeros(P.H, dtype=torch.bool)
        Recalling_percentages: float = 0.1  # 10% of the neurons are required to recall, getting no input from external stimuli.
        mask[:int(P.H * Recalling_percentages)] = 1  # 1 means getting input from weight, 0 means getting input from external stimuli. This only takes effect during recalling.
    else:
        mask = np.loadtxt(config_dir + '/mask.txt', dtype=np.int32)
        mask = torch.tensor(mask, dtype=torch.int32)
        print(mask.shape)
        assert mask.shape == (P.H,), 'mask.txt shape error, the shape should be {}'.format((P.H,))
    
    # load fanin index list
    if not os.path.exists(config_dir + '/H_fanin_idx.txt'):
        print('fanin.txt not found')
        print('Generate fanin.txt according to Parameter.py')
        import utils.generate_fanin_index as generate_fanin_index
        fanin = generate_fanin_index.local_2d_connection(P.H, P.GLOBAL_INDEX_BIAS, P.FAN_IN_H, P.GLOBAL_FAN_IN_H)
        if reorder:
            print("RAC before reorder:", RAC(fanin))
            fanin = fanin_reorder(fanin)
            print("RAC after reorder:", RAC(fanin))
        print(fanin)
    else:
        fanin = np.loadtxt(config_dir + '/H_fanin_idx.txt', dtype=np.int32)
        fanin = torch.tensor(fanin, dtype=torch.int32)
        print(fanin.shape)
        assert fanin.shape == (P.H, P.FAN_IN_H), 'fanin.txt shape error, the shape should be {}, but got {}'.format((P.H, P.FAN_IN_H), fanin.shape)

    if jit:
        os.environ['JIT'] = 'True'

    if not args.periodic:
        from BCPNN.BCPNN_model import BCPNN
    else:
        print("periodic update")
        from BCPNN_periodic.BCPNN_model import BCPNN

    bcpnn:BCPNN = BCPNN(P=P, pattern=Patterns, mask=mask, H_fanin_index=fanin)

    def update_input_output(self:BCPNN, simstep, verbose=False):
        learning = simstep < self.P.time_step * self.P.num_of_pattern
        self.counter += self.spike
        if (simstep + 1) % self.P.time_step == 0:
            # at the end of each pattern, calculate the accuracy and update the input for next pattern
            acc_count = (self.pattern[self.pattern_index] == torch.argmax(self.counter, dim=1)).sum().item()
            accuracy = acc_count / self.P.H
            if not learning and (acc_count == self.P.H):
                self.full_recall_num += 1
            if verbose:
                import datetime
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                print("[{}] INFO: timestep: {}, spikes num: {}, accuracy: {:.4f}".format(
                    timestamp, simstep, torch.sum(self.counter).item(), accuracy))
            self.counter[:] = 0

            # update input for next pattern
            next_step = simstep + 1
            self.pattern_index = (next_step // self.P.time_step) % self.P.num_of_pattern
            self.lginp.copy_((self.eye[self.pattern[self.pattern_index]] + self.P.eps).log())
            next_step_recalling = next_step >= self.P.time_step * self.P.num_of_pattern
            if next_step_recalling:
                # stop update the weights and apply the mask during recalling
                self.P.prn.fill_(.0)
                self.wmask[:] = self.H_mask_tensor.view(self.P.H, 1)

    # main simulation loop
    for t in range(0, 2 * P.time_step * P.num_of_pattern):
        if t == 10: # warm up
            start = time.time()
        if t == P.time_step * P.num_of_pattern:
            mid = time.time()
        bcpnn.run(t=t, learning=t < P.time_step * P.num_of_pattern, verbose=True)
        update_input_output(bcpnn, simstep=t, verbose=True)

    print("Time elapsed: ", time.time() - start)
    print("Train time: ", mid - start)
    print("Test time: ", time.time() - mid)
    print('Simulation finished')
    print(bcpnn.full_recall_num)

    log_file.close()