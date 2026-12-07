"""Pachetul `rag` – asistent RAG pentru suport clienți (magazinul simulat TechNova), tema TWEB P05.

Structura pachetului (în ordinea fluxului de date):
    config.py      – încărcarea configurației (config.yaml + praguri calibrate)
    chunking.py    – încărcarea documentelor, împărțirea în fragmente, contextual chunking
    embeddings.py  – embedding-uri locale (SentenceTransformers, model E5 multilingv)
    indexes.py     – VectorIndex (căutare semantică) și BM25Index (căutare lexicală)
    retriever.py   – retrieverul hibrid cu Reciprocal Rank Fusion
    reranker.py    – reordonarea cu cross-encoder („Reranking / Context selection”)
    llm.py         – clientul pentru LLM-ul local (Ollama)
    generator.py   – generarea răspunsului cu citări + verificările răspunsului
    guard.py       – porțile de abținere („Nu dispun de suficiente informații”)
    pipeline.py    – asamblarea tuturor componentelor: RAGPipeline.ask(întrebare)
    evaluation.py  – metricile experimentului
"""
