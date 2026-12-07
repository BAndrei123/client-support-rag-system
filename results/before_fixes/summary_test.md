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
| answer_correctness_kw       |      0.818 |      0.818 |
| answer_correctness_judge    |      0.636 |      0.545 |
| overall_accuracy            |      0.672 |      0.672 |
| faithfulness                |      0.259 |      0.286 |
| unsupported_answer_rate     |      0.786 |      0.786 |
| hallucination_rate_answered |      0.741 |      0.714 |
| false_abstention_rate       |      0.023 |      0.136 |
| abstention_precision        |      0.75  |      0.333 |
| abstention_recall           |      0.214 |      0.214 |
| abstention_f1               |      0.333 |      0.261 |
| latency_mean_s              |      3.721 |      5.985 |
| latency_p95_s               |      6.075 |      8.284 |