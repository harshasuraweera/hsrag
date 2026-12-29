"""Exercise HSChunk and Chroma with local test doubles for both model calls."""

from pathlib import Path
from unittest.mock import Mock

from hsrag import Answer, from_file
from langchain_core.embeddings import DeterministicFakeEmbedding

model = Mock()
model.with_structured_output.return_value.invoke.return_value = Answer(
    answer="14 days", evidence="Employees get 14 days of annual leave."
)
rag = from_file(
    Path(__file__).with_name("policy.txt"),
    embeddings=DeterministicFakeEmbedding(size=8),
    llm=model,
)
reply = rag.ask("How many annual leave days do employees get?")
print("Retrieved:", reply.docs[0].page_content)
print("Simulated answer:", reply.answer)
print("Quote found:", any(reply.evidence in d.page_content for d in reply.docs))
rag.db.delete_collection()
