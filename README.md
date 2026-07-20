# Causal Diffusion Planner

Code for **"Overshoot-Aware Diffusion Guidance for Nonprehensile Pushing with Mobile Robots"**, currently under review for **CoRL 2026** ([OpenReview](https://openreview.net/forum?id=xYsXfsZfCV)).

This repo trains and evaluates a diffusion-based trajectory planner for nonprehensile multi-box pushing with a mobile robot. It's composed of:

- A **TSP-based assignment** layer ([tsp_planner/](tsp_planner/)) that orders box-to-goal subtasks using the LKH solver.
- A **diffusion trajectory planner** ([trajectory_planner/](trajectory_planner/)) with overshoot-aware guidance for each push subtask.
- A suite of **mobile-robot pushing environments** ([envs_test/](envs_test/), [envs_training/](envs_training/)) for data collection and evaluation.
- **Baselines** ([baselines/](baselines/)): CompDiffuser, Diffusion Policy, and SAM (Spatial Action Maps).



## Robot Demo Videos

[link to dropbox folder, includes both Causal Factorization w/ DPS and Diffusion Policy Demo (8x speed up)](https://www.dropbox.com/scl/fo/ezxq7uwbaeij44ult0618/ABsQK-5lXzg5YQOI3n3EWQ0?rlkey=v3khnixvq7nsu8y4427lvsx8w&st=j2sak4wm&dl=0)
- Our Causal Factorization w/ DPS guidance leads to quicker and more confident box placements by the robot. In the non-guidance Diffusion Policy, the robot takes longer to recognize that a box has been placed and when to retreat. Our guidance also leads to better pushing approaches by the robot.
- The failure mode for Diffusion Policy was hitting an already placed box, whereas our guidance functions reduce the chances of that failure mode.
- NOTE: There is no finetuning done to either of the deployed planners.

## Sim Demo Videos

[link to dropbox folder, includes Causal Factorization w/ DPS in all sim environments (8x speed up)](https://www.dropbox.com/scl/fo/l19tscfzows6hrgofi3hh/AHep17uCgmdMKWbV-bGmk9I?rlkey=8qaxnzankykdmb9y7j5t3l1j1&st=4f4fhl21&dl=0)


## Installation

The repo targets **Python 3.10+**. Works on linux confirmed, havent tested on mac and windows.

### 1. Clone

```bash
git clone <repo-url> Causal_Diffusion_Planner
cd Causal_Diffusion_Planner
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "setuptools<82"
```

### 3. Install Python dependencies

Install Isaac sim first:

```bash
pip install 'isaacsim[all]==6.0.0' --extra-index-url https://pypi.nvidia.com
```

Install PyTorch first (pick the build that matches your CUDA driver — see [pytorch.org](https://pytorch.org/get-started/locally/)). An example:

```bash
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

Then install the rest:

```bash
pip install -r requirements.txt
pip install -e .
```

Then:

```bash
pip install "numba==0.63.1" "llvmlite==0.46.0" "numpy==2.3.1" "matplotlib==3.10.8" "networkx==3.6.1" "typing_extensions==4.12.2" "click==8.1.7" --no-deps
```

### 4. Install the SPFA shortest-path module

```bash
git clone https://github.com/IvanIZ/spfa.git
cd spfa
pip install -e .
cd ..
```

### 5. Install the LKH TSP solver

The planner solves a TSP problem using the LKH solver. This requires the LKH solver to be installed on your computer. Follow the instructions here: https://pypi.org/project/lkh/

To test the planner, run:

```bash
python tsp_planner/test_planner.py
```


## Training

The diffusion planner is trained from teleop demonstrations stored as a Zarr dataset.

**Collect data** — two teleop options:

*2D pygame env:*

```bash
python envs_training/training_offline_methods/collector.py
```

*3D Isaac Sim (ROS 2):* records one rosbag2/mcap bag per episode. NOTE: this version includes a camera on the robot where images are taken from the robot's POV. Build the workspace once:

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws && colcon build && cd ..
```

Then run in **two terminals**. Start the sim first, then the recorder waits on `/sim/episode`:
**IMP**: remember to activate your conda env first
```bash
# Terminal 1 — Isaac sim (.venv has isaacsim); activate the venv LAST so `python` is the Isaac one
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
python envs_training/training_offline_methods_isaac/run_sim.py

# Terminal 2 — teleop + recorder (opens an xterm for the keyboard)
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ros2 launch tb3_pushing collect.launch.py
```

Controls: **arrows** drive, **Q/E** fine turn, **SPACE** stop, **N** discard episode, **ESC** quit. Episodes auto-save on task success; bags land in `data/training_episodes_isaac/bags/<timestamp>/episode_XXXX/`.

**View the camera** (sim running) — check the RGB/depth stream with rqt:

```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

if need to install, do:
```bash
sudo apt install ros-jazzy-rqt-image-view
```

Pick `/camera/color/image_raw` (RGB) or `/camera/aligned_depth_to_color/image_raw` (depth) from the dropdown.

Convert the bags into the training Zarr with [bag_to_zarr.py](ros2_ws/src/tb3_pushing_convert/tb3_pushing_convert/bag_to_zarr.py) *(WIP)*.

**Train the planner** (single GPU):

```bash
python trajectory_planner/training_two_phase_diffusion.py \
    --zarr_path /path/to/replay.zarr \
    --log_dir runs/ \
    --ckpt_dir checkpoints/
```

For multi-GPU DDP training on a SLURM cluster, see [trajectory_planner/multi_gpu_training.sh](trajectory_planner/multi_gpu_training.sh).


## Evaluation

Each evaluation environment is a standalone script under [envs_test/](envs_test/). The shell scripts under [envs_test/eval_scripts/](envs_test/eval_scripts/) show the full usage for each method (interleave, joint, CompDiffuser, Diffusion Policy, SAM). NOTE: interleave = Causal Factorization. A typical run:

```bash
python envs_test/training_dist_1_env.py \
    --model_type interleave \
    --ckpt_path /path/to/checkpoint.pt \
    --n_episodes 50 \
    --goal_tolerance 0.04 \
    --seed 42 \
    --assignment greedy \
    --eval_out_dir eval_results/
```


## Model weights 

[link to dropbox folder](https://www.dropbox.com/scl/fo/8sluersvekvthax3lo63z/AMYHqIME0ByRZfFo4Y441dg?rlkey=lk6sw71410hycz1jn5hcjeqay&st=yrz35fgs&dl=0)
this only includes the models with success in these tasks

## Raw experiment logs

[link to dropbox folder](https://www.dropbox.com/scl/fo/v4gxfhbsgkkd826j3x01a/AM7VeLeEUELB0VKcAlbn2xI?rlkey=rqguxmhyrgnn4b1q758lotztq&st=wfjfauvg&dl=0)
this includes all models tested 
