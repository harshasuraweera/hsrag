# HSRag

**Ask a document.** Get an answer, quote and retrieved chunks.

```python
import hsrag

reply = hsrag.from_file('policy.pdf').ask('How much leave?')
```

A structured reply. By default, embedding and generation use Google APIs. To reuse an existing store and model, use `hsrag.RAG(db, llm)`.

[PyPI](https://pypi.org/project/hsrag/) · [Source](https://github.com/harshasuraweera/hsrag) · [Builds](https://github.com/harshasuraweera/hsrag/actions/workflows/ci.yml)

For a local demo run the offline example with simulated models. For a live run set `GOOGLE_API_KEY` and run `python examples/ask.py`.

Install with Python 3.11+

```sh
python -m pip install hsrag
```

```python
import hsrag

rag = hsrag.from_file("hr_leave_policy.pdf")
reply = rag.ask("How many annual leave days do employees get?")
print(reply.answer, reply.evidence)
print(reply.docs[0].metadata if reply.docs else "No results")
```

Already have a LangChain vector store and chat model? Use `rag = hsrag.RAG(db, llm)` to skip indexing. The store needs `similarity_search(question, k=...)` returning LangChain documents. The chat model needs `with_structured_output` with Pydantic support.

## Defaults

* [HSChunk](https://pypi.org/project/hschunk/) loads one file with 500-character chunks and 100-character overlap. PDF text extraction can differ from PyMuPDF.
* `from_file` embeds all chunks with `models/gemini-embedding-001` and creates a fresh in-memory Chroma collection. Build once and reuse the object. For long-running services, manage the collection lifecycle or supply your own database. Call `rag.db.delete_collection()` only to discard a collection you created for this purpose.
* `ask` retrieves three documents and uses `gemini-3.5-flash-lite` to return a short answer and quote. Empty retrieval skips generation. Inspect the retrieved documents with `reply.docs`. Evaluate the reply separately with `hseval.case(reply)`.
* Google receives document text for embeddings and retrieved text with the question for generation. Charges may apply. Use approved data and providers. For local models supply compatible `embeddings=` and `llm=` objects together.

```python
rag = hsrag.from_file(
    "policy.pdf",
    chunk_size=800,
    chunk_overlap=100,
    model="gemini-3.5-flash-lite",
    embedding_model="models/gemini-embedding-001",
)
reply = rag.ask("How much leave can I carry over?", k=5)
```

The chat model follows [Google's replacement guidance](https://ai.google.dev/gemini-api/docs/deprecations) for Gemini 2.5 Flash. Confirm current model availability in your project. An answer can be wrong even when the quote is real.

## Run locally

```sh
git clone https://github.com/harshasuraweera/hsrag.git
cd hsrag
python -m pip install '.[test]'
python examples/offline.py
python -m pytest -q
```

## Releases

Update the version in `pyproject.toml` and merge it into `main`. Push a matching tag from that commit, for example `git tag v0.1.1 && git push origin v0.1.1`. The CI workflow runs the tests, builds and checks the wheel and source distribution, then publishes both to PyPI using Trusted Publishing. Branch pushes and pull requests run checks only.

## Which package do I need?

| Task | Package | Use it to |
| --- | --- | --- |
| Split documents | [`hschunk`](https://pypi.org/project/hschunk/) | Turn a file into text chunks for indexing |
| Ask a document | [`hsrag`](https://pypi.org/project/hsrag/) | Get an answer, quote and retrieved chunks |
| Draft test cases | [`hsgolden`](https://pypi.org/project/hsgolden/) | Prepare questions and reference answers for review |
| Measure retrieval | [`hsrank`](https://pypi.org/project/hsrank/) | Check the order and coverage of retrieved IDs |
| Check an answer | [`hseval`](https://pypi.org/project/hseval/) | Verify a response inside your Python code |
| Run a test suite | [`hsllmtest`](https://pypi.org/project/hsllmtest/) | Connect a system, run cases and inspect failures |
