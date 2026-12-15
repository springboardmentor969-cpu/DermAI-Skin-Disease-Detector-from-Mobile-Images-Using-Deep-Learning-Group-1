"""add_clinician_review_fields_to_cases

Revision ID: c8f9a2b1d3e4
Revises: b57a1b2c3d4e
Create Date: 2026-12-03 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c8f9a2b1d3e4'
down_revision: Union[str, Sequence[str], None] = 'b57a1b2c3d4e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('cases', schema=None) as batch_op:
        batch_op.add_column(sa.Column('clinician_note', sa.Text(), nullable=True))
        batch_op.add_column(sa.Column('clinician_confirmation', sa.String(length=50), nullable=True))
        batch_op.add_column(sa.Column('clinician_confirmed_class', sa.String(length=20), nullable=True))
        batch_op.add_column(sa.Column('clinician_id', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('reviewed_at', sa.DateTime(timezone=True), nullable=True))
        batch_op.create_index(batch_op.f('ix_cases_clinician_id'), ['clinician_id'], unique=False)
        batch_op.create_foreign_key(
            'fk_cases_clinician_id_users',
            'users',
            ['clinician_id'],
            ['id'],
            ondelete='SET NULL',
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('cases', schema=None) as batch_op:
        batch_op.drop_constraint('fk_cases_clinician_id_users', type_='foreignkey')
        batch_op.drop_index(batch_op.f('ix_cases_clinician_id'))
        batch_op.drop_column('reviewed_at')
        batch_op.drop_column('clinician_id')
        batch_op.drop_column('clinician_confirmed_class')
        batch_op.drop_column('clinician_confirmation')
        batch_op.drop_column('clinician_note')
