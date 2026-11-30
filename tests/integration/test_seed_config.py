"""The shipped config/models.yaml must seed a working registry."""
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[2]


def test_shipped_seed_config_is_valid(tmp_path):
    settings = Settings(_env_file=None, database_url=f"sqlite+aiosqlite:///{(tmp_path / 's.db').as_posix()}",
                        models_config_path=str(ROOT / "config" / "models.yaml"), admin_api_key="k" * 20)
    app = create_app(settings, http_client=httpx.AsyncClient(), run_health_loop=False)
    with TestClient(app) as c:
        h = {"Authorization": "Bearer " + "k" * 20}
        aliases = {m["id"] for m in c.get("/v1/models", headers=h).json()["data"]}
        assert {"fast", "general", "echo", "failover-demo"} <= aliases
        reg = c.app.state.container.registry
        assert reg.models_for_alias("fast")[0].provider_model == "qwen2.5:1.5b"
        assert reg.models_for_alias("analysis")[0].id == "qwen-local-analysis"  # groq disabled by default
        r = c.post("/v1/chat/completions", headers=h, json={"model": "echo", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
