# Drawer Dynamics Simulation and Optimization System

Gaussian Process-based drawer pulling force strategy optimization system.

## Dependencies

```bash
pip install numpy scipy matplotlib scikit-optimize tqdm numba
```

**Required libraries:**
- `numpy` - Numerical computing
- `scipy` - Scientific computing (integration, root finding)
- `matplotlib` - Data visualization
- `scikit-optimize` - Bayesian optimization
- `tqdm` - Progress bar
- `numba` - JIT compilation acceleration

## Project Structure

```
drawer-dynamics-master/
├── Dynamics.py                      # 2D drawer dynamics model
├── Visualize.py                     # Basic visualization
├── Visualize_Enhanced.py            # Enhanced visualization (animation, dashboard)
├── gaussian_process_force_optimizer.py  # Gaussian Process force optimizer
├── MultiObjectiveOptimization.py    # Multi-objective optimization module
│
├── main.py                          # Basic simulation demo
├── test.py                          # Single-objective optimization test
├── test_multi_optimization.py       # Multi-objective optimization test
├── example_usage.py                 # Usage examples
│
└── result/                          # Output directory
    ├── optimization_results.png
    ├── optimization_summary.json
    └── final_optimization_results.npz
```

## Quick Start

### 1. Basic Simulation

```python
import Dynamics as Dy
import Visualize_Enhanced as viz_enhanced

# Set parameters
params = Dy.DrawerParams(
    length=0.40,        # Drawer length (m)
    width=0.30,         # Drawer width (m)
    handle_width=0.15,  # Handle to center distance (m)
    mass=2.0,           # Mass (kg)
    Izz=0.04,           # Moment of inertia (kg·m²)
    wall_gap=0.0        # Wall gap (m)
)

# Run simulation
drawer_system = Dy.DrawerDynamics2D(params=params)
initial_conditions = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # x, y, theta, vx, vy, omega
result = drawer_system.simulate(t_span=(0, 0.5), initial_conditions=initial_conditions)

# Visualization
viz_enhanced.animate_drawer_dynamics_enhanced(
    drawer_system=drawer_system,
    simulation_result=result,
    time_points=result.t,
    show_walls=True,
    show_forces=True
)
```

Run: `python main.py`

### 2. Single-Objective Optimization (Energy Minimization)

```python
from test import single_objective_energy_optimizer

result, optimizer = single_objective_energy_optimizer(
    drawer_params=params,
    target_distance=0.30,
    n_control_points=3,
    n_calls=15
)
```

Run: `python test.py`

### 3. Multi-Objective Optimization

Run: `python test_multi_optimization.py`

## Core Modules

### Dynamics.py
- `DrawerParams` - Drawer parameter class
- `DrawerDynamics2D` - 2D dynamics model
- `simulate()` - Run simulation

### gaussian_process_force_optimizer.py
- `GaussianProcessForceOptimizer` - Gaussian Process optimizer
- Supports energy and time optimization
- Automatically computes optimal force function

### Visualize_Enhanced.py
- `animate_drawer_dynamics_enhanced()` - Animation demo
- `create_physics_dashboard()` - Physics dashboard
- `create_3d_parameter_analysis()` - 3D parameter analysis

## Simulation State Vector

```
state = [x, y, theta, vx, vy, omega]
```

- `x, y` - Drawer center position (m)
- `theta` - Rotation angle around z-axis (rad)
- `vx, vy` - Linear velocity (m/s)
- `omega` - Angular velocity (rad/s)
