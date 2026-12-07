# Rezultate experiment (test, 58 întrebări)

LLM: `qwen2.5:3b` · Judge: `qwen2.5:3b` · Embeddings: `intfloat/multilingual-e5-base` · Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
Praguri: {'tau_sim': 0.83, 'tau_bm25': 8.0, 'tau_rerank': 0.01}

|                             |   baseline |   proposed |   proposed_strict |
|:----------------------------|-----------:|-----------:|------------------:|
| n_questions                 |     58     |     58     |            58     |
| n_answerable                |     44     |     44     |            44     |
| n_unanswerable              |     14     |     14     |            14     |
| recall@1                    |      0.898 |      0.966 |             0.966 |
| recall@3                    |      1     |      1     |             1     |
| recall@5                    |      1     |      1     |             1     |
| hit@3                       |      1     |      1     |             1     |
| answer_correctness_kw       |      0.727 |      0.727 |             0.659 |
| answer_correctness_judge    |      0.568 |      0.591 |             0.568 |
| overall_accuracy            |      0.724 |      0.741 |             0.741 |
| faithfulness                |      0.375 |      0.432 |             0.516 |
| unsupported_answer_rate     |      0.286 |      0.214 |             0     |
| hallucination_rate_answered |      0.625 |      0.568 |             0.484 |
| false_abstention_rate       |      0.182 |      0.227 |             0.295 |
| abstention_precision        |      0.556 |      0.524 |             0.519 |
| abstention_recall           |      0.714 |      0.786 |             1     |
| abstention_f1               |      0.625 |      0.629 |             0.683 |
| latency_mean_s              |      4.086 |      6.584 |             6.725 |
| latency_p95_s               |      6.344 |      8.557 |             9.177 |