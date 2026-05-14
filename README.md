# Smart Building Evacuation System

A real-time intelligent evacuation simulation platform built with Python and Pygame. The system models dynamic fire and smoke propagation, computes composite risk maps, and finds risk-aware evacuation paths for multiple agents across multi-floor buildings.

## Features

- **Dynamic Fire Propagation** — Configurable fire spread with burn probability, heat accumulation, and obstacle blocking
- **Smoke Simulation** — Smoke spreads faster than fire with density decay, temperature tracking, and danger scoring
- **Composite Risk Map** — Weighted combination of fire proximity, smoke density, temperature, and movement cost
- **Risk-Aware Pathfinding** — A*, Dijkstra, and BFS algorithms with risk/smoke/congestion cost functions
- **Dynamic Re-routing** — Automatic path recalculation when danger thresholds are exceeded
- **Blueprint Scanner** — Load floor plans (PNG, JPG) and auto-detect walls using OpenCV
- **Multi-Agent Evacuation** — Simulate 1–200 agents with congestion modeling and bottleneck detection
- **Multi-Floor Support** — Independent floors connected by stairwells with cross-floor pathfinding
- **IoT Sensor System** — Smoke, heat, and motion sensors that influence the risk map
- **Visual Overlays** — Heatmap, smoke density, and fire animation overlays on the grid
- **Real-Time Dashboard** — Danger level, escape time, evacuation stats, and sensor status

## Installation

### Prerequisites

- Python 3.11+
- pip

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd smart-building-evacuation

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

Key packages (see `requirements.txt` for full list):
- `pygame` — Rendering and UI
- `numpy` — Grid operations and vectorized computation
- `networkx` — Graph-based pathfinding (legacy)
- `opencv-python` — Blueprint image processing
- `hypothesis` — Property-based testing

## Running

```bash
# Run the application
python -m smart_evacuation.main

# Or directly
python smart_evacuation/main.py
```

The application opens a resizable window with:
- **Left sidebar** — Tool palette (Set User, Set Exit, Draw Wall, Set Fire, Erase, Set Sensor, Spawn Agent)
- **Center** — Interactive grid (40×25 default)
- **Right sidebar** — Statistics dashboard and controls

### Controls

- **Browse** — Load a blueprint image to auto-detect walls
- **Simulate** — Calculate evacuation path
- **Save Map / Load Map** — Persist and restore map state
- **Reset** — Clear the grid
- **Floor Up/Down** — Navigate between floors

## Project Structure

```
smart_evacuation/
├── main.py                  # Application entry point and event loop
├── core/                    # Shared types, configuration, simulation clock
│   ├── __init__.py
│   ├── types.py             # CellState enum, Position dataclass
│   ├── config.py            # SimulationConfig with validation
│   ├── clock.py             # SimulationClock (tick/pause/resume)
│   ├── building.py          # Floor, BuildingManager (multi-floor)
│   └── map_format.py        # Map save/load (v1.0 and v2.0)
├── simulation/              # Fire and smoke propagation engines
│   ├── __init__.py
│   ├── fire_propagation.py  # FirePropagationModule
│   └── smoke_propagation.py # SmokePropagationModule
├── risk/                    # Composite risk map computation
│   ├── __init__.py
│   └── risk_map.py          # RiskMapSystem
├── pathfinding/             # Risk-aware pathfinding with caching
│   ├── __init__.py
│   └── pathfinder.py        # Pathfinder, PathResult
├── agents/                  # Multi-agent evacuation simulation
│   ├── __init__.py
│   ├── agent.py             # Agent, AgentStats dataclasses
│   └── agent_manager.py     # AgentManager (spawn, step, congestion)
├── sensors/                 # IoT sensor simulation
│   ├── __init__.py
│   └── sensor_system.py     # SensorSystem, SensorType, Sensor
├── vision/                  # Blueprint scanning and image processing
│   ├── __init__.py
│   └── blueprint_scanner.py # BlueprintScanner (PNG/JPG/PDF)
├── engine/                  # Legacy graph-based pathfinding
│   ├── __init__.py
│   ├── graph_manager.py     # GraphManager (original A*/Dijkstra/BFS)
│   └── image_processor.py   # ImageProcessor (original blueprint scan)
├── ui/                      # Dashboard, grid rendering, overlays
│   ├── __init__.py
│   ├── dashboard.py         # Dashboard (sidebar UI, stats, controls)
│   ├── grid_render.py       # GridRender (cell drawing, path animation)
│   └── overlays.py          # Heatmap, smoke, fire overlay functions
└── data/                    # Runtime data (maps, building config)
    ├── maps/                # Saved map JSON files
    └── building.json        # Building configuration

tests/                       # Test suite
├── test_fire_propagation.py
├── test_smoke_propagation.py
├── test_risk_map.py
├── test_pathfinder.py
├── test_agents.py
├── test_building.py
├── test_blueprint_scanner.py
├── test_property_*.py       # Property-based tests (Hypothesis)
└── ...
```

## Modules

### Core (`smart_evacuation.core`)

- `CellState` — IntEnum: WALKABLE, OBSTACLE, EXIT, FIRE, STAIRWELL, ELEVATOR, SENSOR
- `Position` — Dataclass for 2D grid coordinates
- `SimulationConfig` — All tunable parameters with `validate()` method
- `SimulationClock` — Time-step management with pause/resume
- `Floor`, `BuildingManager` — Multi-floor building representation

### Simulation (`smart_evacuation.simulation`)

- `FirePropagationModule` — Vectorized fire spread with configurable probability and heat
- `SmokePropagationModule` — BFS-based smoke spread with density/temperature decay

### Risk (`smart_evacuation.risk`)

- `RiskMapSystem` — Composite risk = weighted(fire_proximity + smoke + temperature + movement + sensors)

### Pathfinding (`smart_evacuation.pathfinding`)

- `Pathfinder` — Risk-aware A*/Dijkstra/BFS with path caching and frame budget
- `PathResult` — Path data with cost, high-risk flag, and algorithm info

### Agents (`smart_evacuation.agents`)

- `Agent` — Individual evacuee with position, speed, path
- `AgentStats` — Evacuation statistics
- `AgentManager` — Spawning, movement, congestion, bottleneck detection

### Sensors (`smart_evacuation.sensors`)

- `SensorSystem` — Smoke/heat/motion sensor network
- `SensorType` — Enum of sensor types
- `Sensor` — Individual sensor dataclass

### Vision (`smart_evacuation.vision`)

- `BlueprintScanner` — Floor plan image to grid conversion (PNG, JPG, PDF)

## Configuration

All simulation parameters are centralized in `smart_evacuation/core/config.py` via the `SimulationConfig` dataclass. Parameters are validated at startup with warnings logged for out-of-range values.

Key parameter groups:

| Group | Parameters | Defaults |
|-------|-----------|----------|
| Grid | rows, cols | 25, 40 |
| Fire | spread_speed, burn_probability, max_heat, heat_increment | 3, 0.3, 1.0, 0.1 |
| Smoke | spread_rate_multiplier, density_decay, temperature_decay | 2.0, 0.15, 5.0 |
| Risk | fire_weight, smoke_weight, temperature_weight, movement_weight | 0.4, 0.3, 0.2, 0.1 |
| Path | distance_weight, risk_weight, smoke_weight, danger_threshold | 1.0, 5.0, 3.0, 0.7 |
| Agents | max_count, default_speed, congestion_capacity, congestion_penalty | 200, 1.0, 3, 2.0 |
| Sensors | smoke_threshold, heat_threshold, influence_radius | 0.3, 60.0, 3 |
| Performance | target_fps, simulation_fps, max_path_calc_ms | 60, 10, 50.0 |

See the `SimulationConfig` docstring for full parameter documentation including valid ranges.

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_fire_propagation.py

# Run property-based tests only
pytest tests/test_property_*.py

# Run with coverage
pytest --cov=smart_evacuation
```

The test suite includes:
- **Unit tests** — Specific scenarios and edge cases for each module
- **Property-based tests** — Universal correctness properties verified across random inputs using Hypothesis
- **Performance tests** — Frame budget and grid size benchmarks

## Architecture Overview

The system follows a layered architecture:

```
┌─────────────────────────────────────────────┐
│                  main.py                     │  Entry point & event loop
├─────────────────────────────────────────────┤
│         UI Layer (dashboard, overlays)       │  Rendering & user interaction
├─────────────────────────────────────────────┤
│    Simulation Loop (fire → smoke → risk →   │  Per-tick state updates
│    sensors → pathfinder → agents)           │
├─────────────────────────────────────────────┤
│  Core (config, types, clock, building)      │  Shared infrastructure
└─────────────────────────────────────────────┘
```

Each simulation tick follows this pipeline:
1. `FirePropagationModule.step()` — Spread fire, update heat
2. `SmokePropagationModule.step()` — Spread smoke, compute density/temperature
3. `SensorSystem.read_all()` — Check sensor thresholds
4. `RiskMapSystem.update()` — Recompute composite risk scores
5. `Pathfinder.check_reroute()` — Detect if paths need recalculation
6. `AgentManager.step()` — Move agents along paths

## License

This project is for educational and research purposes.
