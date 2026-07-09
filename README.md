# BCPNNTorch

This repository contains the code for the AICAS 2026 BCPNN experiments.

## License

This project is released under the MIT License, a permissive open-source license.

## Repository Layout

- `generate_experiments.py`: generates experiment configuration folders and the `run_experiments.sh` helper script.
- `launch.py`: runs a single experiment from one generated configuration folder.
- `drawing.ipynb`: contains the plotting workflow for collecting and visualizing results.
- `BCPNN/` and `BCPNN_periodic/`: model and simulation logic.
- `utils/`: helper utilities for fan-in generation and reordering.

## Requirements

- Python 3.9 or newer
- PyTorch
- NumPy
- Matplotlib

## Usage

### 1. Generate experiment configurations

Run the experiment generator to create per-experiment folders under `experiments/` and generate `run_experiments.sh`:

```bash
python generate_experiments.py
```

Each experiment folder contains `launch_config.json` and `network_parameter.json`.

### 2. Run the experiments

Execute the generated shell script to launch all experiments:

```bash
bash run_experiments.sh
```

Each run writes its output to `experiments/<experiment_name>/log.txt`.

### 3. Draw the figures

Open `drawing.ipynb` and run the notebook cells to collect the logs and generate the plots.

## Notes

- If you want to run a single experiment manually, point `launch.py` to one generated config directory:

```bash
python launch.py --config_dir experiments/naive_100
```

- For the periodic variant, the launcher accepts `--periodic`.

## Releasing to Git

The `.git` directory was removed in the current workspace, so the repository needs to be reinitialized before you can add a remote and push it to your own Git server.

## Planned Additions

Visualization, memory, and recall examples will be added in a later update.