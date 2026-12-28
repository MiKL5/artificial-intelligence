"""Modèle simulé et déterministe, sans réseau ni clé d'API."""

import json
from   pathlib import Path
import re

from nlp   import normalize_french_math, parse_docs_intent
from tools import describe_capabilities, list_doc_categories

_FUNC_NAMES = r"(?:divmod|sqrt|abs|round|factorial)"
_CANDIDATE_EXPR = re.compile(
    rf"(?:(?<!\w)[+\-]\s*)?(?:{_FUNC_NAMES}\s*\(|\d|\.\d|\()(?:{_FUNC_NAMES}|[\d\s.,+\-*/%()])*"
)
_BINARY_OP = re.compile(r"[\d)]\s*(?:\*\*|//|[+\-*/%])")
_FUNC_CALL = re.compile(rf"\b{_FUNC_NAMES}\s*\(")
_TRAILING_JUNK = " \t\n\r.,+-*/%("


def _encode(payload: dict[str, str]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _trim_unmatched_closing_parens(expr: str) -> str:
    """Coupe une expression avant toute parenthèse fermante orpheline."""
    depth = 0
    for index, char in enumerate(expr):
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                return expr[:index]
            depth -= 1
    return expr


def _extract_arithmetic(text: str) -> str | None:
    """Extrait la première expression arithmétique (ou fonction math) en temps linéaire."""
    normalized = normalize_french_math(text)
    for match in _CANDIDATE_EXPR.finditer(normalized):
        candidate = _trim_unmatched_closing_parens(match.group()).rstrip(_TRAILING_JUNK).strip()
        if candidate and (_BINARY_OP.search(candidate) or _FUNC_CALL.search(candidate)):
            return candidate
    return None


def _unknown_response() -> str:
    return _encode(
        {
            "action": "final",
            "answer": f"Je ne sais pas traiter cette demande.\n{describe_capabilities()}",
        }
    )


class FakeLLM:
    """Décide d'un outil (`calculator` ou `search_docs`) ou d'une réponse finale."""

    def __init__(
        self,
        *,
        docs_dir: Path | str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._docs_dir = docs_dir
        self._base_url = base_url

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not messages:
            return _unknown_response()

        last = messages[-1]
        if last.get("role") == "tool":
            content = str(last.get("content", ""))
            tool_name = last.get("name", "")
            if (
                tool_name == "search_docs"
                or content.startswith("Erreur")
                or content.startswith("Aucun ")
            ):
                answer = content
            else:
                answer = f"Le résultat est {content}"
            return _encode({"action": "final", "answer": answer})

        text = str(last.get("content", "")).strip()
        docs_intent = parse_docs_intent(text)
        if docs_intent is not None:
            kind, query = docs_intent
            if kind == "list":
                return _encode(
                    {
                        "action": "final",
                        "answer": list_doc_categories(
                            docs_dir=self._docs_dir,
                            base_url=self._base_url,
                        ),
                    }
                )
            return _encode({"action": "tool", "name": "search_docs", "input": query})

        expression = _extract_arithmetic(text)
        if expression is not None:
            return _encode({"action": "tool", "name": "calculator", "input": expression})

        return _unknown_response()
