# Study notes: rag_bm25

## The concept
BM25 combines inverse document frequency, term frequency saturation, and document length normalization. An inverted index gives the documents containing each query term. A forward record lets the index remove a document from the postings it contributed.

## Why the naive approach fails
Document frequency counts matching documents, whereas term frequency counts tokens. Not all IDF formulas use Lucene's smoothing. An empty document still changes the corpus average, and deletion can leave either stale postings or stale aggregates. A sparse query should visit its postings directly since scanning every document can dominate query time.

## What each check proves
* `ordinary_score` compares Lucene IDF and term saturation to Decimal scores.
* `repeated_query_terms` gives repeated query terms proportional weight while ignoring unseen terms.
* `literal_and_unseen` checks literal token matching and no-match outputs.
* `length_and_empty_documents` checks normalization after several distinct types of additions.
* `removal_updates` checks document frequency and average length after removals.
* `empty_and_reuse` checks empty corpora, zero total length, and ID reuse after deletion.
* `parameter_edges` checks zero saturation, disabled length weighting, and full length weighting.
* `top_k_order` checks lexical ties and explicit, default, and zero cutoffs.
* `validation_and_atomicity` checks the error types and scores after failed operations.
* `sparse_search_speed` compares sparse top-k against a full scan using a workload with one posting per query.

## Five likely questions
1. **Why track total length separately?** It makes the live average constant-time to read and cheap to update after either operation.
2. **Can a frequent term have negative Lucene IDF?** No. The smoothing ratio is positive and log1p of a positive value is positive.
3. **What happens when k1 is zero?** Every present term has saturation factor one, regardless of its frequency or document length.
4. **How do empty documents affect a search?** They have no postings but count toward the document count and average length.
5. **What makes sparse search fast?** It visits posting lists for the query terms and ranks the matching candidates, avoiding work on absent terms and irrelevant documents.
