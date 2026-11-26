"""Research-oriented Streamlit dashboard for the abstract IMB simulator."""

from pathlib import Path

import streamlit as st

from imb.environment import IMBConfig

from visualization.experiment_view import comparison_figure, outcome_figure
from visualization.metrics import available_report_dirs, load_csv, load_json
from visualization.model_manager import discover_checkpoints
from visualization.network_view import topology_figure
from visualization.simulation_view import run_simulation


st.set_page_config(page_title="IMB Research Dashboard", page_icon="🛰️", layout="wide")


def checkpoint_options(kind: str) -> list[str]:
    return [info.path for info in discover_checkpoints() if info.kind == kind]


def render_overview() -> None:
    st.title("IMB research dashboard")
    st.caption("Competitive pursuit-evasion over an abstract simulated graph — no real network interaction")
    columns = st.columns(4)
    columns[0].metric("Environment", "Abstract graph")
    columns[1].metric("Agents", "Attacker + defender")
    columns[2].metric("Learning", "PPO / MAPPO")
    columns[3].metric("Research", "Stages 1–6")
    st.info("Use Simulation to inspect one seeded episode, Experiments to explore Stage 5/6 artifacts, and Checkpoints to inspect locally saved model metadata.")


def render_simulation() -> None:
    st.header("Simulation controls")
    left, right = st.columns([1, 2])
    with left:
        seed = st.number_input("Seed", min_value=0, value=7, step=1)
        nodes = st.slider("Abstract nodes", 3, 24, 8)
        edge_probability = st.slider("Topology edge probability", 0.05, 0.95, 0.25, 0.05)
        max_steps = st.slider("Maximum steps", 5, 120, 40, 5)
        initial_budget = st.slider("Attacker budget", 0, 20, 6)
        monitoring_budget = st.slider("Defender monitoring budget", 0, 10, 3)
        alert_probability = st.slider("Alert probability", 0.0, 1.0, 0.35, 0.05)
        observation_radius = st.slider("Observation radius", 0, 3, 1)
        attacker_selection = st.selectbox("Attacker agent", ["Random", "Rule-based", "PPO checkpoint", "MAPPO checkpoint"])
        defender_selection = st.selectbox("Defender agent", ["Random", "Rule-based", "PPO checkpoint", "MAPPO checkpoint"])
        ppo_paths = checkpoint_options("PPO")
        mappo_paths = checkpoint_options("MAPPO")
        attacker_paths = ppo_paths if attacker_selection == "PPO checkpoint" else mappo_paths
        defender_paths = ppo_paths if defender_selection == "PPO checkpoint" else mappo_paths
        attacker_checkpoint = st.selectbox("Attacker checkpoint", ["None"] + attacker_paths) if "checkpoint" in attacker_selection else None
        defender_checkpoint = st.selectbox("Defender checkpoint", ["None"] + defender_paths) if "checkpoint" in defender_selection else None
        if attacker_checkpoint == "None":
            attacker_checkpoint = None
        if defender_checkpoint == "None":
            defender_checkpoint = None
        run = st.button("Run seeded episode", type="primary")
    if run:
        config = IMBConfig(num_nodes=nodes, edge_probability=edge_probability, max_steps=max_steps, initial_budget=initial_budget, monitoring_budget=monitoring_budget, alert_probability=alert_probability, observation_radius=observation_radius, seed=int(seed))
        try:
            st.session_state["simulation"] = run_simulation(config, attacker_selection, defender_selection, int(seed), attacker_checkpoint, defender_checkpoint)
        except Exception as error:
            st.error(f"Simulation could not start: {error}")
    with right:
        result = st.session_state.get("simulation")
        if result is None:
            st.info("Configure agents and run an episode to view the topology.")
        else:
            st.plotly_chart(topology_figure(result.env), use_container_width=True)
            metrics = st.columns(4)
            metrics[0].metric("Outcome", result.outcome)
            metrics[1].metric("Steps", result.steps)
            metrics[2].metric("Attacker return", f"{result.attacker_return:.2f}")
            metrics[3].metric("Defender return", f"{result.defender_return:.2f}")


def render_experiments() -> None:
    st.header("Experiment comparison")
    directories = available_report_dirs()
    if not directories:
        st.warning("No reports directory is available yet. Run Stage 5 or Stage 6 first.")
        return
    selected = st.selectbox("Report set", directories, format_func=lambda path: str(path))
    summaries = load_json(selected / "summaries.json", [])
    if not summaries and (selected / "summaries.csv").exists():
        summaries = load_csv(selected / "summaries.csv")
    if summaries:
        metric = st.selectbox("Metric", ["zero_sum_return_mean", "attacker_success_rate", "containment_rate", "mean_steps"])
        st.plotly_chart(comparison_figure(summaries, metric), use_container_width=True)
        st.plotly_chart(outcome_figure(summaries), use_container_width=True)
        st.dataframe(summaries, use_container_width=True)
    comparisons = load_json(selected / "comparisons.json", [])
    if comparisons:
        st.subheader("Statistical comparisons")
        st.dataframe(comparisons, use_container_width=True)


def render_checkpoints() -> None:
    st.header("Model checkpoint management")
    checkpoints = discover_checkpoints()
    if not checkpoints:
        st.info("No local .pt checkpoints found under checkpoints/.")
        return
    st.dataframe([{"path": info.path, "kind": info.kind, "observation_size": info.observation_size, "action_count": info.action_count, "size_bytes": info.size_bytes} for info in checkpoints], use_container_width=True)
    st.caption("The dashboard only reads local checkpoint metadata and uses checkpoints for abstract simulation inference. It does not connect to networks or external services.")


overview, simulation, experiments, checkpoints = st.tabs(["Overview", "Simulation", "Experiments", "Checkpoints"])
with overview:
    render_overview()
with simulation:
    render_simulation()
with experiments:
    render_experiments()
with checkpoints:
    render_checkpoints()
