"""Create response notes, recommendations, and audit logs."""

from alembic import op
import sqlalchemy as sa

revision = "0005_create_response_management"
down_revision = "0004_create_digital_twin"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("investigation_notes", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("incident_id", sa.Integer(), sa.ForeignKey("incidents.id"), nullable=False), sa.Column("author", sa.String(120), nullable=False), sa.Column("body", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
    op.create_index("ix_investigation_notes_incident_id", "investigation_notes", ["incident_id"])
    op.create_table("response_recommendations", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("incident_id", sa.Integer(), sa.ForeignKey("incidents.id"), nullable=False), sa.Column("action", sa.String(80), nullable=False), sa.Column("title", sa.String(255), nullable=False), sa.Column("rationale", sa.Text(), nullable=False), sa.Column("priority", sa.String(30), nullable=False), sa.Column("status", sa.String(30), nullable=False), sa.Column("requires_human_approval", sa.Boolean(), nullable=False), sa.Column("context", sa.JSON(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()), sa.Column("decided_at", sa.DateTime(timezone=True)))
    op.create_index("ix_response_recommendations_incident_id", "response_recommendations", ["incident_id"])
    op.create_table("response_audit_logs", sa.Column("id", sa.Integer(), primary_key=True), sa.Column("incident_id", sa.Integer(), sa.ForeignKey("incidents.id"), nullable=False), sa.Column("recommendation_id", sa.Integer(), sa.ForeignKey("response_recommendations.id"), nullable=True), sa.Column("actor", sa.String(120), nullable=False), sa.Column("action", sa.String(80), nullable=False), sa.Column("details", sa.JSON(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()))
    op.create_index("ix_response_audit_logs_incident_id", "response_audit_logs", ["incident_id"])


def downgrade() -> None:
    op.drop_index("ix_response_audit_logs_incident_id", table_name="response_audit_logs")
    op.drop_table("response_audit_logs")
    op.drop_index("ix_response_recommendations_incident_id", table_name="response_recommendations")
    op.drop_table("response_recommendations")
    op.drop_index("ix_investigation_notes_incident_id", table_name="investigation_notes")
    op.drop_table("investigation_notes")
