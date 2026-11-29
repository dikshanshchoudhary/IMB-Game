"""Create isolated digital-twin topology and simulation tables."""

from alembic import op
import sqlalchemy as sa

revision = "0004_create_digital_twin"
down_revision = "0003_event_risk_engine"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("twin_topologies", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("name", sa.String(160), nullable=False), sa.Column("description", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.UniqueConstraint("name"))
    op.create_index("ix_twin_topologies_name", "twin_topologies", ["name"])
    op.create_table("virtual_assets", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("topology_id", sa.Integer(), sa.ForeignKey("twin_topologies.id"), nullable=False), sa.Column("asset_key", sa.String(120), nullable=False), sa.Column("name", sa.String(160), nullable=False), sa.Column("asset_type", sa.String(40), nullable=False), sa.Column("importance", sa.Integer(), nullable=False), sa.Column("state", sa.String(40), nullable=False), sa.Column("configuration", sa.JSON(), nullable=False))
    op.create_index("ix_virtual_assets_topology_id", "virtual_assets", ["topology_id"])
    op.create_index("ix_virtual_assets_asset_key", "virtual_assets", ["asset_key"])
    op.create_table("virtual_connections", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("topology_id", sa.Integer(), sa.ForeignKey("twin_topologies.id"), nullable=False), sa.Column("source_asset_id", sa.Integer(), sa.ForeignKey("virtual_assets.id"), nullable=False), sa.Column("target_asset_id", sa.Integer(), sa.ForeignKey("virtual_assets.id"), nullable=False), sa.Column("channel", sa.String(80), nullable=False), sa.Column("policy", sa.String(30), nullable=False), sa.Column("capacity", sa.Integer(), nullable=False))
    op.create_index("ix_virtual_connections_topology_id", "virtual_connections", ["topology_id"])
    op.create_table("twin_scenarios", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("topology_id", sa.Integer(), sa.ForeignKey("twin_topologies.id"), nullable=False), sa.Column("name", sa.String(160), nullable=False), sa.Column("specification", sa.JSON(), nullable=False), sa.Column("seed", sa.Integer(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
    op.create_index("ix_twin_scenarios_topology_id", "twin_scenarios", ["topology_id"])
    op.create_table("simulation_runs", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("scenario_id", sa.Integer(), sa.ForeignKey("twin_scenarios.id"), nullable=False), sa.Column("status", sa.String(40), nullable=False), sa.Column("seed", sa.Integer(), nullable=False), sa.Column("step_count", sa.Integer(), nullable=False), sa.Column("state", sa.JSON(), nullable=False), sa.Column("generated_event_ids", sa.JSON(), nullable=False), sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.Column("finished_at", sa.DateTime(timezone=True)))
    op.create_index("ix_simulation_runs_scenario_id", "simulation_runs", ["scenario_id"])


def downgrade() -> None:
    op.drop_table("simulation_runs")
    op.drop_index("ix_twin_scenarios_topology_id", table_name="twin_scenarios")
    op.drop_table("twin_scenarios")
    op.drop_index("ix_virtual_connections_topology_id", table_name="virtual_connections")
    op.drop_table("virtual_connections")
    op.drop_index("ix_virtual_assets_asset_key", table_name="virtual_assets")
    op.drop_index("ix_virtual_assets_topology_id", table_name="virtual_assets")
    op.drop_table("virtual_assets")
    op.drop_index("ix_twin_topologies_name", table_name="twin_topologies")
    op.drop_table("twin_topologies")
