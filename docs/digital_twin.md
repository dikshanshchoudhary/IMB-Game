# IMB Digital Twin

The Digital Twin is an isolated, NetworkX-backed representation of a synthetic network. It stores virtual assets and declarative connections, creates reproducible scenarios, and sends generated events through the existing Event Processing and Risk Assessment Engine.

## Safety boundary

The module does not open sockets, scan hosts, execute commands, exploit services, or change real infrastructure. A containment action changes only a virtual asset's database state to `simulated_contained`. Detection remains fail-closed: simulation requests return an error when the model registry has no validated active artifact.

## Database

Apply migrations from `backend`:

```powershell
alembic upgrade head
```

Migration `0004_create_digital_twin` creates `twin_topologies`, `virtual_assets`, `virtual_connections`, `twin_scenarios`, and `simulation_runs`.

## API

All Digital Twin endpoints use the existing `X-IMB-API-Key` boundary.

```text
POST /api/v1/digital-twin/topologies
GET  /api/v1/digital-twin/topologies
GET  /api/v1/digital-twin/topologies/{topology_id}
POST /api/v1/digital-twin/topologies/{topology_id}/assets
POST /api/v1/digital-twin/topologies/{topology_id}/connections
POST /api/v1/digital-twin/topologies/{topology_id}/scenarios
POST /api/v1/digital-twin/scenarios/{scenario_id}/simulate
GET  /api/v1/digital-twin/simulations?topology_id={id}
```

Scenario specifications are JSON and remain declarative. For example:

```json
{
  "resource_budget": 100,
  "monitoring": ["security-1"],
  "events": [
    {
      "event_type": "suspicious_connection",
      "asset_id": "server-1",
      "severity": 80,
      "features": {"bytes": 100},
      "resource_cost": 2,
      "contain": true
    }
  ]
}
```

`features` must match the active Sentinel model's registered feature schema. The example is suitable only for a test registry or a model that declares `bytes`; it is not a fabricated production prediction. Each simulation step invokes the event engine, which persists the event, prediction, transparent risk factors, alert, and correlation record.

## Frontend

Run the API and frontend separately:

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
cd ..\frontend
npm.cmd run dev
```

Open the `Network Digital Twin` page to create a topology and add virtual assets. The SVG graph uses deterministic NetworkX layout coordinates and displays the virtual state only.
