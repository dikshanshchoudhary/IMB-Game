"""Interactive research console for the abstract IMB simulator."""

import streamlit as st

from imb.environment import IMBConfig
from visualization.experiment_view import comparison_figure, outcome_figure
from visualization.metrics import available_report_dirs, load_csv, load_json
from visualization.model_manager import discover_checkpoints
from visualization.network_view import topology_figure
from visualization.simulation_view import run_simulation, state_figure, trace_figure


st.set_page_config(page_title="IMB Research Console", page_icon="IMB", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.imb-hero { padding: 1.2rem 1.4rem; border-radius: 16px; background: linear-gradient(120deg,#102a43,#1f5f8b); color: white; margin-bottom: 1rem; }
.imb-hero h1 { margin: 0; font-size: 2.1rem; }
.imb-hero p { margin: .35rem 0 0; color: #d9ecff; }
.imb-card { border: 1px solid #d9e2ec; border-radius: 12px; padding: 1rem; min-height: 100px; background: #f8fbff; }
.imb-card h4 { margin: 0 0 .35rem; color: #102a43; }
.imb-muted { color: #52606d; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)


def checkpoint_options(kind: str) -> list[str]:
    return [info.path for info in discover_checkpoints() if info.kind == kind]


def render_overview() -> None:
    checkpoints = discover_checkpoints()
    reports = available_report_dirs()
    st.markdown('<div class="imb-hero"><h1>IMB Research Console</h1><p>Explore competitive pursuit-evasion dynamics in a reproducible, abstract network simulator.</p></div>', unsafe_allow_html=True)
    cards = st.columns(4)
    cards[0].metric("Abstract nodes", "3-24")
    cards[1].metric("Local checkpoints", len(checkpoints))
    cards[2].metric("Report sets", len(reports))
    cards[3].metric("Safety boundary", "Abstract only")
    st.subheader("Research workflow")
    columns = st.columns(3)
    columns[0].markdown('<div class="imb-card"><h4>1 - Simulate</h4><p class="imb-muted">Configure topology, budgets, partial observation, and baseline or learned agents. Replay any episode by seed.</p></div>', unsafe_allow_html=True)
    columns[1].markdown('<div class="imb-card"><h4>2 - Compare</h4><p class="imb-muted">Filter Stage 5/6 report artifacts by scenario and policy pair, then inspect outcome rates and returns.</p></div>', unsafe_allow_html=True)
    columns[2].markdown('<div class="imb-card"><h4>3 - Audit</h4><p class="imb-muted">Inspect checkpoint metadata before using a model. Compatibility is visible without loading external services.</p></div>', unsafe_allow_html=True)
    st.info("Use the navigation in the sidebar. All data is local: the dashboard does not scan, connect to, or control real networks.")


def render_simulation() -> None:
    st.title("Live abstract simulation")
    st.caption("Seeded episode replay with topology, reward trace, and state transitions.")
    with st.form("simulation_form"):
        left, middle, right = st.columns(3)
        with left:
            seed = st.number_input("Seed", min_value=0, value=7, step=1)
            nodes = st.slider("Abstract nodes", 3, 24, 8)
            edge_probability = st.slider("Topology edge probability", 0.05, 0.95, 0.25, 0.05)
            max_steps = st.slider("Maximum steps", 5, 120, 40, 5)
        with middle:
            initial_budget = st.slider("Attacker budget", 0, 20, 6)
            monitoring_budget = st.slider("Defender monitoring budget", 0, 10, 3)
            alert_probability = st.slider("Alert probability", 0.0, 1.0, 0.35, 0.05)
            observation_radius = st.slider("Observation radius", 0, 3, 1)
        with right:
            attacker_selection = st.selectbox("Attacker agent", ["Random", "Rule-based", "PPO checkpoint", "MAPPO checkpoint"])
            defender_selection = st.selectbox("Defender agent", ["Random", "Rule-based", "PPO checkpoint", "MAPPO checkpoint"])
            attacker_checkpoint = None
            defender_checkpoint = None
            if "checkpoint" in attacker_selection:
                choices = ["None"] + checkpoint_options("PPO" if attacker_selection.startswith("PPO") else "MAPPO")
                attacker_checkpoint = st.selectbox("Attacker checkpoint", choices)
                attacker_checkpoint = None if attacker_checkpoint == "None" else attacker_checkpoint
            if "checkpoint" in defender_selection:
                choices = ["None"] + checkpoint_options("PPO" if defender_selection.startswith("PPO") else "MAPPO")
                defender_checkpoint = st.selectbox("Defender checkpoint", choices)
                defender_checkpoint = None if defender_checkpoint == "None" else defender_checkpoint
        run = st.form_submit_button("Run seeded episode", type="primary", use_container_width=True)
    if run:
        config = IMBConfig(num_nodes=nodes, edge_probability=edge_probability, max_steps=max_steps, initial_budget=initial_budget, monitoring_budget=monitoring_budget, alert_probability=alert_probability, observation_radius=observation_radius, seed=int(seed))
        try:
            st.session_state["simulation"] = run_simulation(config, attacker_selection, defender_selection, int(seed), attacker_checkpoint, defender_checkpoint)
        except Exception as error:
            st.error(f"Simulation could not start: {error}")
    result = st.session_state.get("simulation")
    if result is None:
        st.info("Configure the episode above and run it to populate the replay workspace.")
        return
    metrics = st.columns(6)
    metrics[0].metric("Outcome", result.outcome)
    metrics[1].metric("Steps", result.steps)
    metrics[2].metric("Attacker return", f"{result.attacker_return:.2f}")
    metrics[3].metric("Defender return", f"{result.defender_return:.2f}")
    metrics[4].metric("Detected", "Yes" if result.env.state.detected else "No")
    metrics[5].metric("Contained", "Yes" if result.env.state.contained else "No")
    network_tab, rewards_tab, state_tab = st.tabs(["Network view", "Reward telemetry", "State timeline"])
    with network_tab:
        st.plotly_chart(topology_figure(result.env), use_container_width=True)
    with rewards_tab:
        st.plotly_chart(trace_figure(result), use_container_width=True)
    with state_tab:
        st.plotly_chart(state_figure(result), use_container_width=True)
    st.subheader("Episode trace")
    st.dataframe(result.trace, use_container_width=True, hide_index=True)


def render_experiments() -> None:
    st.title("Experiment lab")
    st.caption("Explore locally generated Stage 5/6 artifacts. Empty results are shown as empty -- not inferred or fabricated.")
    directories = available_report_dirs()
    if not directories:
        st.warning("No report directory is available yet. Run the independent evaluation pipeline first.")
        return
    selected = st.selectbox("Report set", directories, format_func=lambda path: str(path))
    summaries = load_json(selected / "summaries.json", [])
    if not summaries and (selected / "summaries.csv").exists():
        summaries = load_csv(selected / "summaries.csv")
    if not summaries:
        st.warning("This report set contains no summaries.json or summaries.csv records.")
        return
    scenarios = sorted({str(row.get("scenario", "unknown")) for row in summaries})
    policies = sorted({f"{row.get('attacker_policy', '?')} vs {row.get('defender_policy', '?')}" for row in summaries})
    filters = st.columns(2)
    with filters[0]:
        selected_scenarios = st.multiselect("Scenario filter", scenarios, default=scenarios)
    with filters[1]:
        selected_policies = st.multiselect("Policy-pair filter", policies, default=policies)
    filtered = [row for row in summaries if str(row.get("scenario", "unknown")) in selected_scenarios and f"{row.get('attacker_policy', '?')} vs {row.get('defender_policy', '?')}" in selected_policies]
    metric_candidates = ["zero_sum_return_mean", "mean_attacker_return", "attacker_success_rate", "containment_rate", "detection_rate", "mean_steps"]
    metric_options = [metric for metric in metric_candidates if any(metric in row for row in filtered)] or metric_candidates
    metric = st.selectbox("Primary metric", metric_options)
    st.plotly_chart(comparison_figure(filtered, metric), use_container_width=True)
    st.plotly_chart(outcome_figure(filtered), use_container_width=True)
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    comparisons = load_json(selected / "comparisons.json", [])
    if comparisons:
        st.subheader("Statistical comparisons")
        st.dataframe(comparisons, use_container_width=True, hide_index=True)
    assumptions = load_json(selected / "assumptions.json", {})
    if assumptions:
        with st.expander("Method assumptions"):
            st.json(assumptions)


def render_checkpoints() -> None:
    st.title("Model registry")
    st.caption("Local checkpoint inventory and compatibility metadata for abstract inference only.")
    checkpoints = discover_checkpoints()
    if not checkpoints:
        st.info("No local .pt checkpoints found under checkpoints/.")
        return
    rows = [{"path": info.path, "kind": info.kind, "observation_size": info.observation_size, "action_count": info.action_count, "size_bytes": info.size_bytes} for info in checkpoints]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    selected = st.selectbox("Inspect checkpoint", [row["path"] for row in rows])
    info = next(item for item in checkpoints if item.path == selected)
    left, right = st.columns(2)
    with left:
        st.metric("Algorithm", info.kind)
        st.metric("Observation width", info.observation_size)
    with right:
        st.metric("Action count", info.action_count)
        st.metric("File size", f"{info.size_bytes:,} bytes")
    st.json({"path": info.path, "kind": info.kind, "observation_size": info.observation_size, "action_count": info.action_count})


page = st.sidebar.radio("Navigate", ["Overview", "Live simulation", "Experiment lab", "Model registry"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("IMB - research console")
if page == "Overview":
    render_overview()
elif page == "Live simulation":
    render_simulation()
elif page == "Experiment lab":
    render_experiments()
else:
    render_checkpoints()
st.markdown("---")
st.caption("IMB uses abstract simulated mechanics only. No real network interaction, scanning, exploitation, or operational cyber capability is included.")
