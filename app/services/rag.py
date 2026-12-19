"""The RAG pipeline: question -> retrieve -> build prompt -> LLM -> cited answer."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from app.exceptions import UpstreamServiceError
from app.schemas import AskResponse, Source
from app.services.llm import get_chat_model
from app.services.prompting import (
    HUMAN_PROMPT,
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
    extract_citation_numbers,
    format_context,
    normalize_citations,
)
from app.services.retrieval import retrieve

SNIPPET_CHARS = 300


def answer_question(
    db: Session,
    question: str,
    top_k: int | None = None,
    document_ids: list[int] | None = None,
) -> AskResponse:
    # 1. RETRIEVE: vector search for the most relevant chunks.
    chunks = retrieve(db, question, top_k=top_k, document_ids=document_ids)

    # Guardrail: with nothing relevant, skip the LLM entirely. This saves money
    # and prevents the model from making something up.
    if not chunks:
        return AskResponse(answer=NOT_FOUND_MESSAGE, sources=[])

    # 2. AUGMENT: put the numbered chunks into the prompt.
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
    )

    # 3. GENERATE: prompt -> chat model -> plain string (a LangChain "chain").
    chain = prompt | get_chat_model() | StrOutputParser()
    try:
        answer = chain.invoke({"context": format_context(chunks), "question": question})
    except Exception as exc:
        raise UpstreamServiceError(f"The language model request failed: {exc}") from exc

    # Normalise model-specific markers (e.g. 【1†L1-L4】) to [1] for the UI.
    answer = normalize_citations(answer).strip()

    # 4. CITE: work out which excerpts the model actually used.
    cited = extract_citation_numbers(answer, max_ref=len(chunks))
    sources = [
        Source(
            ref=i,
            document_id=c.document_id,
            filename=c.filename,
            page=c.page_number,
            score=round(c.score, 4),
            snippet=c.content[:SNIPPET_CHARS],
            cited=i in cited,
        )
        for i, c in enumerate(chunks, start=1)
    ]
    return AskResponse(answer=answer, sources=sources)
