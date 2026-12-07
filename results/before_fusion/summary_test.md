# Rezultate experiment (test, 58 întrebări)

LLM: `qwen2.5:3b` · Judge: `qwen2.5:3b` · Embeddings: `intfloat/multilingual-e5-base` · Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
Praguri: {'tau_sim': 0.83, 'tau_bm25': 8.0, 'tau_rerank': 0.01}

|                             |   baseline |   proposed |   proposed_strict |
|:----------------------------|-----------:|-----------:|------------------:|
| n_questions                 |     58     |     58     |            58     |
| n_answerable                |     44     |     44     |            44     |
| n_unanswerable              |     14     |     14     |            14     |
| recall@1                    |      0.898 |      0.943 |             0.943 |
| recall@3                    |      1     |      1     |             1     |
| recall@5                    |      1     |      1     |             1     |
| hit@3                       |      1     |      1     |             1     |
| answer_correctness_kw       |      0.727 |      0.773 |             0.705 |
| answer_correctness_judge    |      0.568 |      0.636 |             0.614 |
| overall_accuracy            |      0.724 |      0.776 |             0.776 |
| faithfulness                |      0.35  |      0.436 |             0.485 |
| unsupported_answer_rate     |      0.286 |      0.214 |             0     |
| hallucination_rate_answered |      0.65  |      0.564 |             0.515 |
| false_abstention_rate       |      0.182 |      0.182 |             0.25  |
| abstention_precision        |      0.556 |      0.579 |             0.56  |
| abstention_recall           |      0.714 |      0.786 |             1     |
| abstention_f1               |      0.625 |      0.667 |             0.718 |
| latency_mean_s              |      4.141 |      6.441 |             6.172 |
| latency_p95_s               |      6.302 |      8.754 |             8.897 |