# Rezultate experiment (test, 58 întrebări)

LLM: `qwen2.5:3b` · Judge: `qwen2.5:3b` · Embeddings: `intfloat/multilingual-e5-base` · Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
Praguri: {'tau_sim': 0.83, 'tau_bm25': 8.0, 'tau_rerank': 0.01}

|                             |   baseline |   proposed |
|:----------------------------|-----------:|-----------:|
| n_questions                 |     58     |     58     |
| n_answerable                |     44     |     44     |
| n_unanswerable              |     14     |     14     |
| recall@1                    |      0.898 |      0.943 |
| recall@3                    |      1     |      1     |
| recall@5                    |      1     |      1     |
| hit@3                       |      1     |      1     |
| answer_correctness_kw       |      0.795 |      0.545 |
| answer_correctness_judge    |      0.614 |      0.477 |
| overall_accuracy            |      0.672 |      0.655 |
| faithfulness                |      0.28  |      0.444 |
| unsupported_answer_rate     |      0.714 |      0     |
| hallucination_rate_answered |      0.72  |      0.556 |
| false_abstention_rate       |      0.091 |      0.386 |
| abstention_precision        |      0.5   |      0.452 |
| abstention_recall           |      0.286 |      1     |
| abstention_f1               |      0.364 |      0.622 |
| latency_mean_s              |      4.311 |      6.257 |
| latency_p95_s               |      6.548 |      8.942 |