# IMB - Competitive Pursuit-Evasion Cybersecurity Simulator

IMB is a research-oriented, dataset-free simulator for studying competitive pursuit-evasion dynamics under partial observability and resource constraints. It uses an abstract graph world: an attacker moves toward a designated target and a defender monitors and contains the attacker. The project is deliberately isolated from real systems and does not implement exploitation, malware, credential theft, persistence, unauthorized scanning, or operational evasion.

## Project status

Stages 1-8 are implemented:

- abstract Gymnasium environment and topology generation;
- random and rule-based baselines;
- independent PPO;
- centralized-training/decentralized-execution MAPPO;
- self-play, opponent pools, robustness scenarios, and ablations;
- multi-seed research evaluation with confidence intervals and statistical comparisons;
- Streamlit/Plotly interactive dashboard;
- Colab execution notebook, release documentation, and presentation outline.

The included checkpoints and reports are short local smoke artifacts. They verify that the pipeline runs; they are not claims that MAPPO, PPO, self-play, or any policy is superior.

## Architecture

```text
imb/
  environment/    abstract graph world, state, actions, rewards, configuration
  agents/         random and rule-based policies
  algorithms/     PPO and MAPPO networks, buffers, updates, checkpoints
  training/       PPO/MAPPO training loops and YAML loaders
  experiments/    robustness scenarios, opponent pools, checkpoint adapters
  research/       multi-seed statistics, comparisons, exports
visualization/    Streamlit dashboard and Plotly views
configs/          reproducible Stage 1-6 configurations
tests/            unit, integration, reproducibility, and visualization tests
docs/             architecture, environment, methods, experiments, results, research notes
notebooks/        Colab wrapper that calls repository code
checkpoints/      local model artifacts; ignored by Git by default
logs/             local TensorBoard artifacts; ignored by Git by default
reports/          local experiment outputs; ignored by Git by default
```

See [docs/architecture.md](docs/architecture.md), [docs/environment.md](docs/environment.md), [docs/algorithms.md](docs/algorithms.md), and [docs/research.md](docs/research.md) for the detailed design.

## Requirements

- Python 3.11 or newer
- NumPy, NetworkX, Gymnasium, PyYAML
- PyTorch and TensorBoard for reinforcement learning
- SciPy and Matplotlib for research evaluation
- Streamlit and Plotly for the dashboard
- pytest for validation

The verified local run used Python 3.15. The project declares Python `>=3.11`; compatibility with every future Python release still requires separate CI validation.

## Installation

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,rl,dashboard]"
```

## Validation

```powershell
python -m pytest -q
python -m imb.environment.smoke_test
```

The repository currently has 33 automated tests covering environment contracts, baseline behavior, PPO, MAPPO, training, research statistics, experiment reproducibility, and dashboard helpers. Do not report a test result without rerunning the command in the target environment.

## Training

```powershell
python -m imb.training.train_ppo --config configs/stage3_ppo.yaml --device cpu
python -m imb.training.train_ppo --config configs/stage3_ppo_defender.yaml --device cpu
python -m imb.training.train_mappo --config configs/stage4_mappo.yaml --device cpu
```

Use CUDA only after the CPU tests and smoke runs pass:

```powershell
python -m imb.training.train_mappo --config configs/stage4_mappo.yaml --device cuda
```

Training is simulation-generated and dataset-free. Checkpoints are written under `checkpoints/` and TensorBoard event files under `logs/`.

## Research evaluation

```powershell
python -m imb.experiments.run_stage5 --episodes 3 --seed 1000 --output-dir reports/stage5

python -m imb.research.run_stage6 \
  --seeds 10 \
  --episodes-per-seed 20 \
  --bootstrap-samples 10000 \
  --output-dir reports/stage6 \
  --ppo-attacker-checkpoint checkpoints/stage3/attacker_ppo.pt \
  --ppo-defender-checkpoint checkpoints/stage3/defender_ppo.pt \
  --mappo-checkpoint checkpoints/stage4/mappo.pt
```

The evaluation treats seeds as independent clusters, uses seed-level bootstrap confidence intervals, Wilson intervals for binary rates, and paired sign-flip tests for matched comparisons. Read [docs/experiments.md](docs/experiments.md) before interpreting outputs.

## Dashboard

```powershell
streamlit run visualization/dashboard.py
```

Open `http://localhost:8501`. The dashboard reads local reports and checkpoints, renders the abstract topology, runs seeded abstract episodes, and never connects to real networks.

## Google Colab

Open [notebooks/imb_colab_training.ipynb](notebooks/imb_colab_training.ipynb), set the repository URL or upload the project to `/content/IMB`, install `.[dev,rl,dashboard]`, run the CPU smoke cells, then select CUDA for longer experiments if available. The notebook orchestrates repository commands; it is not a replacement implementation.

## Artifacts and GitHub publication

`.gitignore` excludes local checkpoints, logs, reports, caches, and virtual environments. This keeps the source repository lightweight, but it means trained models and result files must be attached to a release, stored in an external artifact registry, or explicitly force-added after review. Do not commit secrets, personal paths, generated caches, or unreviewed results.

## Safety and ethics

IMB uses only abstract node IDs, graph edges, simulated alerts, resource budgets, and containment flags. It is intended for research into multi-agent learning and defensive decision-making, not operational cybersecurity. See [docs/research.md](docs/research.md) for limitations and ethical boundaries.

## License and citation

No license or citation metadata has been asserted in this repository. Add the project owner-approved license and citation details before public release; do not assume that an absent license permits reuse.

## Product foundation: Phase 1

The existing simulator and Streamlit research dashboard remain intact. A separate product foundation now lives in [backend/](backend/) and [frontend/](frontend/):

- React + TypeScript + Vite + Tailwind-style dark enterprise console;
- FastAPI service with `/api/v1/health` and `/api/v1/status`;
- PostgreSQL-ready SQLAlchemy session and Alembic migration for the initial user model;
- environment-backed settings through [.env.example](.env.example);
- Docker Compose services for PostgreSQL, backend, and frontend;
- explicit development states instead of fabricated AI detections, trained models, incidents, or risk scores.

### Product foundation commands

```powershell
Copy-Item .env.example .env
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Run the product stack with Docker:

```powershell
docker compose up --build
```

The product UI is served at `http://localhost:5173`, the API at `http://localhost:8000`, and API documentation at `http://localhost:8000/docs`. The existing research dashboard remains available with `streamlit run visualization/dashboard.py`.

## Sentinel model management

[Sentinel ML V1](docs/sentinel_ml_v1.md) provides the classical training pipeline. The validated artifact registry, activation, rollback, and inference contract are documented in [docs/model_management.md](docs/model_management.md). The Model Management page never displays a model as trained or active unless the registry has validated its real artifact and checksum.

The FastAPI inference service is documented in [docs/detection_inference.md](docs/detection_inference.md). It requires the configured API key, an active validated artifact, and an exact registered feature schema.

The additive PyTorch classifier and autoencoder pipeline is documented in [docs/dl_v1.md](docs/dl_v1.md). It preserves the existing classical candidates, exports genuine PyTorch checkpoints plus registry-compatible adapters, and requires held-out comparisons before activation.

## Incident response

The analyst-facing response workflow is documented in [docs/response_workflow.md](docs/response_workflow.md). It provides explainable recommendations, notes, explicit approval/rejection, Digital Twin-only simulated containment, closure reasons, and audit history. Apply all migrations with `alembic upgrade head` before starting the backend.

## Digital Twin

The isolated NetworkX Digital Twin is documented in [docs/digital_twin.md](docs/digital_twin.md). It manages virtual assets, connections, declarative scenarios, and simulation history, and routes synthetic events through the existing event-risk engine. It never connects to real infrastructure or performs scanning, exploitation, or traffic control. Apply migration `0004_create_digital_twin` with `alembic upgrade head`, then open the `Network Digital Twin` page in the frontend.
