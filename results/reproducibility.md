# Reproducing Thesis Results

How to regenerate the figures and tables of the MSc thesis
*"Model Predictive Control-based Rendezvous and Contact of Autonomous Space Vehicles"*.

> **Version.** All thesis results were produced with the code at tag `thesis-version`.
> Later commits fix bugs and change function signatures, so results on `main` can differ.
> To run the thesis code:
>
> ```bash
> git checkout thesis-version
> ```

For new experiments, see the post-thesis example in the README.

Python-simulation results (Sections 4.2–4.3) can be regenerated from this repository.
Gazebo and in-lab results (Section 4.4) cannot: they were produced with code from the KTH Space Robotics Lab, in Gazebo and on the ATMOS testbed. For each of those, a Python-only approximation is described.

Common setup:

```bash
python3 -m venv .venv && source .venv/bin/activate #recommended
pip install -r requirements.txt
```

Set `plt_show = True` to display plots, and/or `plt_save = True` to save them to `outputs/`, at the top of each scenario file.

---

## Python simulation

### Translation — Example I (Fig. 4.1, 4.2, Table 4.1)
- Script: `scenarios/<TODO>.py`
- Changes from file defaults: <TODO / none>
- Run: `python run_simulator.py <TODO>`
- Notes: <TODO>

### Translation with rotation — Example II (Fig. 4.3, 4.4, Table 4.2)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Path following — decaying ellipse (Fig. 4.5, 4.6, 4.7, Table 4.3)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Path following — sinusoid (Fig. 4.8, 4.9, 4.10, Table 4.4)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Obstacle avoidance — low safety-margin weight, Example I (Fig. 4.11, 4.12, Table 4.5)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Obstacle avoidance — high safety-margin weight, Example II (Fig. 4.13, 4.14, Table 4.6)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Entry cone constraint (Fig. 4.15, 4.16, Table 4.7)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Multi-obstacle avoidance (Fig. 4.17, Table 4.8)
- Script:
- Changes from file defaults:
- Run:
- Notes:

### Docking alignment (Fig. 4.18, 4.19, Table 4.9)
- Script:
- Changes from file defaults:
- Run:
- Notes:

---

## Gazebo and in-lab experiments (not reproducible from this repo)

### RVC Example I — standard approach, Gazebo (Fig. 4.21, Tables 4.10, 4.11)
- Produced with:
- Controller: `src/controllers/mpc_ros_version.py`
- Python-only approximation:
  - Script: `scenarios/ros_scenario.py`
  - Set: initial chaser / target / obstacle positions from Table 4.10
  - Run:
  - Expect differences because: <TODO: no Gazebo physics/sensors, plant-model fixes after `thesis-version`, ...>

### RVC Example II, Gazebo (Fig. 4.22, Tables 4.12, 4.13)
- Produced with:
- Controller:
- Python-only approximation:
  - Script:
  - Set:
  - Run:
  - Expect differences because:

### RVC matching the experimental setup, Gazebo (Fig. 4.23, 4.24)
- Produced with:
- Controller:
- Python-only approximation:
  - Script:
  - Set:
  - Run:
  - Expect differences because:

### In-lab experiment on ATMOS (Fig. 4.25–4.28, Table 4.14)
- Produced with:
- Hardware / testbed:
- Controller:
- What was run: <TODO: segment of the trajectory, tethered/untethered>
- Python-only approximation: same as the experimental-setup scenario above.

