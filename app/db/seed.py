"""Populate providers/models from the YAML seed file when the DB is empty."""
import logging
from pathlib import Path

import yaml
from sqlalchemy import func, select

from app.core.logging import log_event
from app.db.database import Database
from app.db.models import Model, Provider

logger = logging.getLogger(__name__)


async def seed_if_empty(db: Database, config_path: str) -> bool:
    async with db.sessionmaker() as session:
        count = await session.scalar(select(func.count()).select_from(Provider))
        if count:
            return False
        path = Path(config_path)
        if not path.exists():
            log_event(logger, "seed file not found; starting with empty registry", logging.WARNING, path=str(path))
            return False
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for p in data.get("providers", []):
            session.add(Provider(**p))
        await session.flush()
        for m in data.get("models", []):
            m.setdefault("display_name", m["id"])
            session.add(Model(**m))
        await session.commit()
        log_event(
            logger, "seeded registry",
            providers=len(data.get("providers", [])), models=len(data.get("models", [])),
        )
        return True
