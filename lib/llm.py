from openai import OpenAI
from pydantic import ValidationError
from tavily import TavilyClient

from .models import RetrievalEvaluation, RetrievedDocument


class StructuredOutputError(RuntimeError):
    """Raised when an evaluator cannot produce valid structured output."""


def _documents_text(documents: list[RetrievedDocument]) -> str:
    return "\n\n".join(
        f"[{index}] source={document.source}\n{document.content}"
        for index, document in enumerate(documents, start=1)
    )


class OpenAIRetrievalEvaluator:
    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model

    def evaluate(
        self, query: str, documents: list[RetrievedDocument]
    ) -> RetrievalEvaluation:
        messages = [
            {
                "role": "system",
                "content": (
                    "Judge whether the supplied evidence directly answers the "
                    "video-game question. Do not use prior knowledge. Return a "
                    "JSON object with exactly these fields: useful (boolean), "
                    "confidence (number from 0 to 1), reason (string), "
                    "missing_information (array of strings), and relevant_sources "
                    "(array containing only exact source values copied from the "
                    "evidence that directly support the answer)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\nEvidence:\n{_documents_text(documents)}"
                ),
            },
        ]
        last_error: Exception | None = None
        for attempt in range(2):
            if attempt:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Return only valid JSON. Both missing_information and "
                            "relevant_sources must be JSON arrays."
                        ),
                    }
                )
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
            )
            try:
                return RetrievalEvaluation.model_validate_json(
                    response.choices[0].message.content or "{}"
                )
            except ValidationError as error:
                last_error = error
        raise StructuredOutputError(
            "Evaluator returned invalid structured output"
        ) from last_error


class OpenAIAnswerComposer:
    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model

    def compose(self, query: str, documents: list[RetrievedDocument]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the video-game question in concise English using "
                        "only the evidence. Mention uncertainty explicitly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\nEvidence:\n{_documents_text(documents)}"
                    ),
                },
            ],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()


class TavilySearchClient:
    def __init__(self, api_key: str):
        self.client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int) -> list[dict]:
        response = self.client.search(
            query=query,
            topic="general",
            search_depth="advanced",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False,
        )
        return response.get("results", [])
