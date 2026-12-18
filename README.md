# Getting documents into a vector index without re-embedding everything nightly

I've built RAG ingestion on Databricks with Azure OpenAI embeddings and Vector Search. This is the same set of decisions in a form you can run on a laptop, with invented policy documents and SQLite standing in for the index. No client data, no client code.

The thing I learned doing that work is that retrieval quality was mostly a data engineering problem. People wanted to talk about which embedding model to use. Meanwhile the chunks started halfway through sentences, a retired policy was still sitting in the index, and every run re-embedded the entire corpus because nobody had worked out what "changed" meant.

## Chunking follows the document

Headings first, then paragraphs, and only cut inside a paragraph when it's genuinely too long — and then on sentence boundaries. A fixed 500-token window with overlap is easier to write and it will happily put the end of the refund policy and the start of the shipping policy in one chunk.

Every chunk carries its heading trail, and the trail goes into the text that gets embedded, not just the metadata:

```
Returns > Exceptions > Damaged on arrival

If something arrives damaged, the 30 day window doesn't apply...
```

"30 days" on its own retrieves badly. The heading is often the only place the topic gets named at all.

## What "changed" means

A chunk's identity is a hash of its heading trail and its text. Not its position. Positional IDs mean that inserting one paragraph near the top of a document makes every chunk after it look new, and you pay to re-embed a file that barely changed. There's a test for exactly that case.

The embedding model is part of the identity question too. `known_hashes()` asks what's stored for this document *and this model*, because vectors from two models in one index don't raise an error. They just quietly return nonsense.

And the delete pass runs every time, including runs where nothing was embedded. A document that only lost a paragraph has no new chunks at all, so if deletion is tied to embedding, that paragraph stays in the index forever. That's how a chatbot ends up quoting a policy that was retired last year.

```bash
python src/ingest.py ingest sample_data/docs
# documents=2  chunks=9  embedded=9  unchanged=0  deleted=0
python src/ingest.py ingest sample_data/docs
# documents=2  chunks=9  embedded=0  unchanged=9  deleted=0
python src/ingest.py search "damaged item photo refund"
```

## About the local embedder

The default provider hashes words into a vector. It is not semantic search, and I don't want a demo implying otherwise — it won't connect "refund" to "money back." It exists so the ingestion logic can be tested end to end without an API key, which is the part of this repo I'd actually defend.

`--provider azure` uses Azure OpenAI over plain HTTP, reading the endpoint and key from the environment. In Databricks those belong in a secret scope.

## Access control belongs in the query

`search()` filters on metadata before it ranks. Taking the top five and then discarding the ones someone isn't allowed to see gives you two results and a confused user. On Unity Catalog the same idea means the vector index inherits the source table's permissions, which is a much better answer than reimplementing permissions in application code.

## Tests, and what isn't here

```bash
python -m unittest discover -s tests
```

Ten tests: heading hierarchy, sections not bleeding into each other, insertion stability, sentence-boundary splits, idempotent reruns, removed sections and deleted documents leaving the index, and a model change forcing a full re-embed.

What's missing is an evaluation set, and I feel that gap more than the others. Without a list of real questions and the chunks that should answer them, "the chunking is better now" is an opinion. I'd also add hybrid search before I'd add a reranker — policy documents are full of exact terms, product codes, and section numbers, and pure vector search is bad at those in a way that surprises people.

PDFs aren't handled either. In practice the extraction step needed its own attention, because tables came out as soup and headers and footers ended up in every chunk. That's a real piece of work and I'd rather leave it out than pretend a five-line `pdfplumber` call solves it.
