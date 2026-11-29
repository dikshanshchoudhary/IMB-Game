"""create detection prediction history"""

from alembic import op
import sqlalchemy as sa


revision = "0002_detection_records"
down_revision = "0001_create_users"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "detection_records",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_id", sa.String(length=255), nullable=False),
        sa.Column("predicted_class", sa.String(length=120), nullable=False),
        sa.Column("probabilities", sa.JSON(), nullable=True),
        sa.Column("risk_indicators", sa.JSON(), nullable=False),
        sa.Column("feature_hash", sa.String(length=64), nullable=False),
        sa.Column("processing_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_detection_records_model_id", "detection_records", ["model_id"])
    op.create_index("ix_detection_records_created_at", "detection_records", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_detection_records_created_at", table_name="detection_records")
    op.drop_index("ix_detection_records_model_id", table_name="detection_records")
    op.drop_table("detection_records")
