import os
import json

def basic_config(
    name: str,
    jit: bool = False,
    reorder: bool = False,
    H: int = 256,
    M: int = 100,
    num_of_pattern: int = 10,
    GLOBAL_FAN_IN_H: int = 256,
    GLOBAL_FAN_IN_M: int = 100,
    GLOBAL_INDEX_BIAS: int = 0,
    FAN_IN_H: int = 100,
    device: str = "cuda"
):
    return {
        "name": name,
        "launch_config": {
            "jit": jit,
            "reorder": reorder
        },
        "network_parameter": {
            "H": H,
            "M": M,
            "num_of_pattern": num_of_pattern,
            "GLOBAL_FAN_IN_H": GLOBAL_FAN_IN_H,
            "GLOBAL_FAN_IN_M": GLOBAL_FAN_IN_M,
            "GLOBAL_INDEX_BIAS": GLOBAL_INDEX_BIAS,
            "FAN_IN_H": FAN_IN_H,
            "device": device
        }
    }

experiments = []


# naive experiments
for i in range(1, 9):
    experiments.append(basic_config(name=f"naive_{100*i}", jit=False, reorder=False, H=100*i, GLOBAL_FAN_IN_H=100*i))
# JIT experiments
for i in range(1, 9):
    experiments.append(basic_config(name=f"JIT_{100*i}", jit=True, reorder=False, H=100*i, GLOBAL_FAN_IN_H=100*i))
# JIT reorder experiments
for i in range(1, 9):
    experiments.append(basic_config(name=f"JIT_reorder_{100*i}", jit=True, reorder=True, H=100*i, GLOBAL_FAN_IN_H=100*i))
# JIT reorder periodic experiments
for i in range(1, 9):
    experiments.append(basic_config(name=f"JIT_reorder_periodic_{100*i}", jit=True, reorder=True, H=100*i, GLOBAL_FAN_IN_H=100*i))


experiment_dir = "experiments"
if not os.path.exists(experiment_dir):
    os.mkdir(experiment_dir)

# create a directory for each experiment
for experiment in experiments:
    name = experiment["name"]
    name = os.path.join(experiment_dir, name)
    config_dir = os.path.join(os.getcwd(), name)
    if not os.path.exists(config_dir):
        os.mkdir(config_dir)

    # Write launch_config.json
    with open(os.path.join(config_dir, 'launch_config.json'), 'w') as f:
        json.dump(experiment["launch_config"], f)

    # Write network_parameter.json
    if "network_parameter" in experiment:
        with open(os.path.join(config_dir, 'network_parameter.json'), 'w') as f:
            json.dump(experiment["network_parameter"], f)

# Create a bash script to run each experiment
bash_script = os.path.join(os.getcwd(), 'run_experiments.sh')
with open(bash_script, 'w') as f:
    for experiment in experiments:
        name = experiment["name"]
        name = os.path.join(experiment_dir, name)
        config_dir = os.path.join(os.getcwd(), name)
        f.write(f'echo "Running {name} experiment"\n')
        if "periodic" in experiment["name"]:
            f.write(f'python launch.py --config_dir {config_dir} --periodic\n')
        else:
            f.write(f'python launch.py --config_dir {config_dir}\n')
        f.write('echo "Finished"\n\n')