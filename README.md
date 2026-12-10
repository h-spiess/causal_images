# Causal Images

Using [BlenderProc](https://github.com/DLR-RM/BlenderProc) to create training images from a Structural Causal Model (SCM).

## Representational Complexity Extension

This fork extends `causal_images` to generate controlled, low-resolution (`64×64`) classification benchmarks of increasing semantic (`A1`–`A3`) and nuisance (`B0`–`B4`) complexity, with strict counterfactual test sets for evaluating DNN representational similarity measures. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full design, experimental plan, and decision log.

> **Note:** This representational-complexity extension (design documentation and implementation on the `complexity-benchmark` branch) is coded by Antigravity (Google DeepMind's AI coding assistant).

## Setup

The package must be installed into Blender's addons, for example with

`pip install . -t ./Blender/3.3/scripts/addons/`

## Example

### Run

Sample from the SCM and render:

`blenderproc run main.py sample --output_dir outputs/basic --scene_num_samples=5 --sampling_config examples/basic/sampling.json --fixed_config examples/basic/config.json`

Generate counterfactuals from previous output:

`blenderproc run main.py counterfactual --input_dir outputs/basic  --output_dir outputs/basic_counterfactual  --interventions_path examples/counterfactual/interventions.py`

Export output as data/labels:

`blenderproc run main.py export --input_dir outputs/basic --output_dir outputs/basic_export --to_image`

Original image
![Original image](images/original.jpeg)

Counterfactual  image
![Counterfactual image](images/counterfactual.jpeg)

### Visualize

Visualize a generated image:

`blenderproc vis hdf5 outputs/basic/0/0.hdf5`
