import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hsrag import RAG, Answer, from_file
from langchain_core.embeddings import DeterministicFakeEmbedding


def model():
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = Answer(
        answer="14 days", evidence="14 days"
    )
    return llm


def test_existing_db():
    db, llm = Mock(), model()
    doc = SimpleNamespace(page_content="14 days")
    db.similarity_search.return_value = [doc]
    reply = RAG(db, llm).ask("Days?", k=2)
    db.similarity_search.assert_called_once_with("Days?", k=2)
    assert reply.docs == (doc,)
    messages = llm.with_structured_output.return_value.invoke.call_args.args[0]
    assert json.loads(messages[-1][1]) == {"question": "Days?", "chunks": ["14 days"]}


def test_empty_retrieval_skips_generation():
    db, llm = Mock(), model()
    db.similarity_search.return_value = []
    reply = RAG(db, llm).ask("Days?")
    assert reply.answer == "I don't know" and reply.evidence == ""
    llm.with_structured_output.return_value.invoke.assert_not_called()


@pytest.mark.parametrize(("question", "k"), [("", 1), ("Q", 0), ("Q", -1), ("Q", True)])
def test_invalid_input(question, k):
    with pytest.raises(ValueError):
        RAG(Mock(), model()).ask(question, k=k)


def test_real_chunker_and_chroma(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Staff receive 14 days of leave.")
    embedding = DeterministicFakeEmbedding(size=8)
    first = from_file(path, embeddings=embedding, llm=model())
    path.write_text("New policy.")
    second = from_file(path, embeddings=embedding, llm=model())
    a, b = first.ask("Days?"), second.ask("Days?")
    assert a.answer == "14 days"
    assert [doc.page_content for doc in a.docs] == ["Staff receive 14 days of leave."]
    assert a.docs[0].metadata["filename"] == "policy.txt"
    assert [doc.page_content for doc in b.docs] == ["New policy."]
    first.db.delete_collection()
    second.db.delete_collection()
