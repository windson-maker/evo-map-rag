import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
from datetime import datetime, timedelta
from evo_map_rag.capsule.atlas_client import AtlasClient, AtlasSearchCapsule
from evo_map_rag.capsule.base import SearchResult
from evo_map_rag.core.transformers import HyDETransformer, IdentityTransformer

@pytest.mark.asyncio
async def test_atlas_search_capsule_hyde_integration():
    """
    Verify that the HyDE transformer is correctly integrated and 
    used in the AtlasSearchCapsule query process.
    """
    # 1. Setup Mock Data
    mock_results = [
        {
            "doc_id": "doc_1",
            "content": "content 1",
            "score": 10.0,
            "metadata": {},
            "temporal_multiplier": 1.0,
            "created_at": datetime.utcnow()
        }
    ]

    # 2. Mock the AtlasClient
    mock_client = MagicMock(spec=AtlasClient)
    mock_client.hybrid_search = AsyncMock(return_value=mock_results)

    # 3. Mock the LLM for HyDE
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value="This is a hypothetical answer.")

    # 4. Setup Transformer
    hyde_transformer = HyDETransformer(llm_client=mock_llm)

    # 5. Initialize Capsule with Transformer
    with patch('evo_map_rag.capsule.atlas_client.AtlasClient', return_value=mock_client):
        capsule = AtlasSearchCapsule(
            "mongodb://mock", 
            "test_db", 
            "test_col", 
            "test_index",
            transformer=hyde_transformer
        )
        
        original_query = "What is RAG?"
        response = await capsule.query(original_query, top_k=1)

    # 6. Assertions
    # Check if HyDE was called
    mock_llm.generate.assert_called_once()
    
    # Check if the transformed query was used in the client's search
    mock_client.hybrid_search.assert_called_once_with(
        query_text="This is a hypothetical answer.",
        vector=None,
        top_k=1
    )
    
    # Check if the response contains the correct metadata
    assert response.original_query == original_query
    assert response.transformed_query == "This is a hypothetical answer."
    assert len(response.results) == 1

@pytest.mark.asyncio
async def test_atlas_search_capsule_identity_transformer():
    """Verify that IdentityTransformer works (no change to query)."""
    mock_results = []
    mock_client = MagicMock(spec=AtlasClient)
    mock_client.hybrid_search = AsyncMock(return_value=mock_results)

    transformer = IdentityTransformer()

    with patch('evo_map_rag.capsule.atlas_client.AtlasClient', return_value=mock_client):
        capsule = AtlasSearchCapsule("mongodb://mock", "test_db", "test_col", "test_index", transformer=transformer)
        query = "Direct query"
        await capsule.query(query, top_k=1)

    mock_client.hybrid_search.assert_called_once_with(
        query_text=query,
        vector=None,
        top_k=1
    )

if __name__ == "__main__":
    import sys
    # Manual run support
    asyncio.run(test_atlas_search_capsule_hyde_integration())
    asyncio.run(test_atlas_search_capsule_identity_transformer())
    print("All HyDE integration tests passed!")
