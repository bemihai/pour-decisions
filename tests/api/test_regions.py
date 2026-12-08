"""Region description API and persistence against an isolated cellar."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.api.dependencies import get_description_model, get_reranker, get_retriever
from src.api.routes import regions, wines
from src.database.db import get_db_connection, initialize_database
from src.database.models import Region
from src.database.repository import BottleRepository, ProducerRepository, RegionRepository, WineRepository
from src.database.repository.grape import GrapeRepository


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Use a real shared region record and mock only generation boundaries."""
    path = tmp_path / "cellar.db"
    assert initialize_database(path)
    region_repo = RegionRepository(path)
    region_id = region_repo.get_or_create("Puglia", "Italy", "Puglia IGT")
    with get_db_connection(path) as conn:
        conn.executemany(
            "INSERT INTO wines(id, source, wine_name, wine_type, region_id) VALUES (?, 'manual', 'Test', 'Red', ?)",
            [(1, region_id), (2, region_id)],
        )
        conn.commit()
    for module in (wines, regions):
        monkeypatch.setattr(module, "WineRepository", lambda: WineRepository(path))
        monkeypatch.setattr(module, "ProducerRepository", lambda: ProducerRepository(path))
        monkeypatch.setattr(module, "RegionRepository", lambda: region_repo)
    monkeypatch.setattr(wines, "BottleRepository", lambda: BottleRepository(path))
    monkeypatch.setattr(wines, "GrapeRepository", lambda: GrapeRepository(path))
    monkeypatch.setenv("TAVILY_API_KEY", "")
    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="Puglia is a wine region in southern Italy."))
    retriever = MagicMock()
    retriever.aretrieve = AsyncMock(return_value=[{"document": "Puglia is a wine region in Italy.", "distance": 0.1}])
    app = FastAPI()
    app.include_router(wines.router)
    app.include_router(regions.router)
    app.dependency_overrides[get_description_model] = lambda: model
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_reranker] = lambda: None
    return TestClient(app), region_repo, region_id, model, retriever


def test_read_generate_regenerate_and_share_region_description(api: tuple) -> None:
    """GET stays read-only and both wines see each successful POST."""
    client, repository, region_id, model, retriever = api
    assert client.get("/api/wines/1").json()["region_description"] is None
    model.ainvoke.assert_not_called()
    retriever.aretrieve.assert_not_called()
    for description in ("A supported Puglia description.", "A regenerated Puglia description."):
        model.ainvoke.return_value = AIMessage(content=description)
        response = client.post(f"/api/regions/{region_id}/description", json={"use_web_search": False})
        assert response.status_code == 200
        assert response.json()["success"] is True
        assert response.json()["description"] == description
        assert repository.get_by_id(region_id).description == description
        for wine_id in (1, 2):
            assert client.get(f"/api/wines/{wine_id}").json()["region_description"] == description
    assert model.ainvoke.await_count == 2


def test_unknown_region_and_failed_regeneration_preserve_cache(api: tuple) -> None:
    """Missing IDs return 404; failed generation returns 502 with cached text intact."""
    client, repository, region_id, model, _ = api
    assert client.post("/api/regions/999/description").status_code == 404
    model.ainvoke.assert_not_called()
    assert repository.update_description(region_id, "Keep previous description")
    model.ainvoke.side_effect = RuntimeError("model unavailable")
    response = client.post(f"/api/regions/{region_id}/description", json={"use_web_search": False})
    assert response.status_code == 502
    assert "retry" in response.json()["detail"]
    assert repository.get_by_id(region_id).description == "Keep previous description"
    assert client.get("/api/wines/2").json()["region_description"] == "Keep previous description"


def test_context_options_and_repository_missing_id(api: tuple) -> None:
    """Disabled context uses one model call; updates never create missing records."""
    client, repository, region_id, model, retriever = api
    response = client.post(
        f"/api/regions/{region_id}/description", json={"use_rag_context": False, "use_web_search": False}
    )
    assert response.status_code == 200
    assert response.json()["success"] is True
    model.ainvoke.assert_awaited_once()
    assert "Use general-knowledge fallback" in model.ainvoke.await_args.args[0]
    retriever.aretrieve.assert_not_called()
    assert repository.update_description(999, "Impossible") is False


def test_insufficient_identity_returns_neutral_response(api: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambiguous region retains saved text and never calls the model."""
    client, repository, region_id, model, _ = api
    monkeypatch.setattr(
        repository,
        "get_by_id",
        lambda _id: Region(id=region_id, primary_name="Puglia", country="", description="Stored description."),
    )
    response = client.post(
        f"/api/regions/{region_id}/description", json={"use_rag_context": False, "use_web_search": False}
    )
    assert response.status_code == 200
    assert response.json()["success"] is False
    assert response.json()["description"] is None
    assert response.json()["error"] == "insufficient_context"
    model.ainvoke.assert_not_called()
