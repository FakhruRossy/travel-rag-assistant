from app.rag.retriever import RetrievedChunk


def chunk(n=1, similarity=0.9, filename="paket_bali.pdf", title="Paket Bali", page=1, content="isi"):
    return RetrievedChunk(content=content, similarity=similarity, filename=filename,
                          page=page, doc_title=title, chunk_id=str(n))
