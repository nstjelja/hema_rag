from unittest.mock import MagicMock, patch
import main


def test_find_similar_techniques():
    result = main.find_similar_techniques.invoke({"play_id": 0})
    assert len(result) != 0
    assert "play_id" in result[0]
    assert "text" in result[0]


def test_find_similar_techniques_negative():
    result = main.find_similar_techniques.invoke({"play_id": -1})
    assert len(result) == 0

def test_getPlayById():
    result = main.getPlayById.invoke({"play_id": 0})
    assert "play_id" in result
    assert "text" in result
    assert result["play_id"] == 0
    assert result["text"] != ""

def test_get_collections():
    result = main.get_collections.invoke({})
    assert isinstance(result, list)
    assert "paulus_hector_mair_dussack" in result