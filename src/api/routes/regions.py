"""Explicit, asynchronous generation of reusable region descriptions."""

import asyncio
from typing import Union

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.language_models import BaseChatModel

from src.agents.description_service import DescriptionService, InsufficientDescriptionContext
from src.api.dependencies import get_description_model, get_reranker, get_retriever
from src.api.schemas.wines import DescriptionRequest, DescriptionResponse
from src.database.repository import ProducerRepository, RegionRepository, WineRepository
from src.retrieval import ChromaRetriever, DocumentReranker, HybridRetriever
from src.utils import logger

router = APIRouter(prefix="/api/regions", tags=["regions"])


@router.post("/{region_id}/description", response_model=DescriptionResponse)
async def generate_region_description(
    region_id: int,
    body: DescriptionRequest | None = None,
    model: BaseChatModel | None = Depends(get_description_model),
    retriever: Union[HybridRetriever, ChromaRetriever, None] = Depends(get_retriever),
    reranker: DocumentReranker | None = Depends(get_reranker),
) -> DescriptionResponse:
    """Generate or regenerate on explicit request, retaining the cache on failure."""
    repository = RegionRepository()
    region = await asyncio.to_thread(repository.get_by_id, region_id)
    if region is None:
        raise HTTPException(status_code=404, detail=f"Region {region_id} not found")
    options = body or DescriptionRequest()
    try:
        service = DescriptionService(
            model=model,
            retriever=retriever,
            reranker=reranker,
            use_rag_context=options.use_rag_context,
            use_web_search=options.use_web_search,
            wine_repo=WineRepository(),
            producer_repo=ProducerRepository(),
            region_repo=repository,
        )
        description = await service.aget_region_description(region, force_regenerate=True)
        if not description:
            raise HTTPException(
                status_code=502,
                detail="Could not generate a supported region description. Check retrieval and model availability, "
                "then retry. Any previous description has been kept.",
            )
        return DescriptionResponse(success=True, description=description)
    except InsufficientDescriptionContext:
        return DescriptionResponse(success=False, description=None, error="insufficient_context")
    except HTTPException:
        raise
    except Exception as error:
        logger.error("Region description failed for %s: %s", region_id, type(error).__name__)
        raise HTTPException(status_code=502, detail="Region description could not be saved. Please retry.") from error
