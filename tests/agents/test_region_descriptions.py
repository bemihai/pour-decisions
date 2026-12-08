"""Region generation evidence controls, cache preservation, and provenance."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from src.agents.description_service import DescriptionService, InsufficientDescriptionContext
from src.database.db import initialize_database
from src.database.models import Region
from src.database.repository import RegionRepository


@pytest.fixture
def setup_service(tmp_path: Path) -> tuple:
    """Use an isolated region store with mocked retrieval and model boundaries."""
    path = tmp_path / "cellar.db"
    assert initialize_database(path)
    repository = RegionRepository(path)
    region_id = repository.get_or_create("Puglia", "Italy", "Puglia IGT")
    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="A supported description of Puglia."))
    retriever = MagicMock()
    retriever.aretrieve = AsyncMock(return_value=[{"document": "Puglia produces wine in Italy.", "distance": 0.1}])
    service = DescriptionService(
        model=model,
        retriever=retriever,
        use_web_search=False,
        config={"description_generation": {"enable_web_search": False}},
        wine_repo=MagicMock(),
        producer_repo=MagicMock(),
        region_repo=repository,
    )
    return service, repository, region_id, model, retriever


async def test_generation_cache_regeneration_and_provenance(setup_service: tuple) -> None:
    """A region's description is reused until an explicit regeneration."""
    service, repository, region_id, model, retriever = setup_service
    region = repository.get_by_id(region_id)
    first = await service.aget_region_description(region)
    assert first == repository.get_by_id(region_id).description
    assert await service.aget_region_description(repository.get_by_id(region_id)) == first
    assert model.ainvoke.await_count == 1
    model.ainvoke.return_value = AIMessage(content="A different supported Puglia description.")
    second = await service.aget_region_description(region, force_regenerate=True)
    assert second != first
    assert repository.get_by_id(region_id).description == second
    prompt = model.ainvoke.call_args.args[0]
    assert "Puglia - Puglia IGT" in prompt
    assert "Puglia produces wine in Italy." in prompt
    assert service.region_execution_provenance.mode == "description_region"
    assert (
        service.region_execution_provenance.to_trace_attributes()[
            "pour_decisions.prompt.region_description.source_hash"
        ]
        == service.region_prompt_record.source_hash
    )
    assert retriever.aretrieve.await_count == 2


async def test_region_without_country_is_unavailable_without_model_call(setup_service: tuple) -> None:
    """A region name alone does not determine its country or wine context."""
    service, _, _, model, _ = setup_service
    service.use_rag_context = False
    with pytest.raises(InsufficientDescriptionContext):
        await service.aget_region_description(Region(id=12, primary_name="Puglia", country=""))
    model.ainvoke.assert_not_called()


@pytest.mark.parametrize("failure", ["model", "empty", "save"])
async def test_failure_retains_cached_description(
    setup_service: tuple, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed regeneration never changes the object or persisted description."""
    service, repository, region_id, model, retriever = setup_service
    repository.update_description(region_id, "Previously cached description")
    region = repository.get_by_id(region_id)
    if failure == "model":
        model.ainvoke.side_effect = RuntimeError("unavailable")
    elif failure == "empty":
        model.ainvoke.return_value = AIMessage(content="")
    elif failure == "unrelated":
        retriever.aretrieve.return_value = [{"document": "Bordeaux wine", "distance": 0.1}]
    elif failure == "retrieval":
        retriever.aretrieve.side_effect = RuntimeError("unavailable")
    elif failure == "save":
        monkeypatch.setattr(repository, "update_description", MagicMock(return_value=False))
    assert await service.aget_region_description(region, force_regenerate=True) is None
    assert region.description == "Previously cached description"
    assert repository.get_by_id(region_id).description == "Previously cached description"


@pytest.mark.parametrize("source", ["absent", "rejected", "failed", "disabled"])
async def test_missing_evidence_uses_one_fallback(setup_service: tuple, source: str) -> None:
    """Region fallback excludes rejected evidence and persists one result."""
    service, repository, region_id, model, retriever = setup_service
    region = repository.get_by_id(region_id)
    if source == "rejected":
        retriever.aretrieve.return_value = [{"document": "Bordeaux wine", "distance": 0.1}]
    elif source == "failed":
        retriever.aretrieve.side_effect = RuntimeError("unavailable")
    elif source == "disabled":
        service.use_rag_context = False
    else:
        retriever.aretrieve.return_value = []
    model.ainvoke.return_value = AIMessage(content="Based on general knowledge, Puglia may make red wine.")
    assert await service.aget_region_description(region) == model.ainvoke.return_value.content
    model.ainvoke.assert_awaited_once()
    assert repository.get_by_id(region_id).description == model.ainvoke.return_value.content
    prompt = model.ainvoke.await_args.args[0]
    assert "Use general-knowledge fallback" in prompt
    assert "Bordeaux wine" not in prompt


async def test_web_fallback_requires_matching_region(setup_service: tuple) -> None:
    """Only a named region result can replace missing local context."""
    service, repository, region_id, model, retriever = setup_service
    retriever.aretrieve.return_value = []
    service.use_web_search = True
    service._web_search_available = True
    engine = MagicMock()
    engine.search.return_value = [{"title": "Bordeaux", "snippet": "Unrelated wine region"}]
    service._web_search_engine = engine
    assert await service.aget_region_description(repository.get_by_id(region_id), force_regenerate=True)
    assert model.ainvoke.await_count == 1
    assert "Bordeaux" not in model.ainvoke.await_args.args[0]
    engine.search.return_value = [{"title": "Puglia", "snippet": "Puglia produces wine in Italy."}]
    assert await service.aget_region_description(repository.get_by_id(region_id), force_regenerate=True)
    engine.search.assert_called_with(
        "Puglia - Puglia IGT Italy wine region grapes styles climate", search_type="general", max_results=3
    )
