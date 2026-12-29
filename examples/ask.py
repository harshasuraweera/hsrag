"""Ask about a fictional handbook using Google APIs. Requires GOOGLE_API_KEY."""

from pathlib import Path

import hsrag

rag = hsrag.from_file(Path(__file__).with_name("policy.txt"))
reply = rag.ask("How many annual leave days do employees get?")
print(reply.answer)
print(reply.evidence)
print([d.metadata["chunk_index"] for d in reply.docs])
