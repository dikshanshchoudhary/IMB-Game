"""create event processing and risk assessment tables"""
from alembic import op
import sqlalchemy as sa

revision = "0003_event_risk_engine"
down_revision = "0002_detection_records"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("events", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("event_type", sa.String(80), nullable=False), sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False), sa.Column("source", sa.String(255), nullable=False), sa.Column("asset_id", sa.String(255), nullable=False), sa.Column("correlation_key", sa.String(255), nullable=False), sa.Column("severity", sa.Integer(), nullable=False), sa.Column("asset_importance", sa.Integer(), nullable=False), sa.Column("payload", sa.JSON(), nullable=False), sa.Column("normalized_features", sa.JSON(), nullable=False), sa.Column("status", sa.String(40), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("event_predictions", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False), sa.Column("model_id", sa.String(255), nullable=False), sa.Column("model_version", sa.String(120), nullable=False), sa.Column("predicted_class", sa.String(120), nullable=False), sa.Column("probabilities", sa.JSON(), nullable=True), sa.Column("confidence", sa.Float(), nullable=True), sa.Column("processing_ms", sa.Float(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("risk_assessments", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False), sa.Column("score", sa.Float(), nullable=False), sa.Column("band", sa.String(30), nullable=False), sa.Column("factors", sa.JSON(), nullable=False), sa.Column("methodology_version", sa.String(40), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("alerts", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False), sa.Column("title", sa.String(255), nullable=False), sa.Column("priority", sa.String(30), nullable=False), sa.Column("status", sa.String(30), nullable=False), sa.Column("explanation", sa.JSON(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("incidents", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("incident_key", sa.String(255), unique=True, nullable=False), sa.Column("priority", sa.String(30), nullable=False), sa.Column("status", sa.String(30), nullable=False), sa.Column("event_count", sa.Integer(), nullable=False), sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False), sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False), sa.Column("summary", sa.Text(), nullable=False))
    for table, column in [("events", "event_type"), ("events", "asset_id"), ("events", "correlation_key"), ("events", "created_at"), ("event_predictions", "event_id"), ("risk_assessments", "event_id"), ("alerts", "event_id"), ("alerts", "priority"), ("incidents", "incident_key")]:
        op.create_index(f"ix_{table}_{column}", table, [column])


def downgrade() -> None:
    for table in ["incidents", "alerts", "risk_assessments", "event_predictions", "events"]:
        op.drop_table(table)
