"""Boucle d'appel d'outils : modèle → outil → résultat, jusqu'à la réponse finale."""

from   collections.abc import Callable, Mapping
import json
from   typing import Protocol

from tools import TOOLS

MAX_STEPS = 5

ToolFn  = Callable[[str], str]
TraceFn = Callable[[str], None]


class LLM(Protocol):
    """Interface minimale attendue pour un modèle de langage."""

    def complete(self, messages: list[dict[str, str]]) -> str: ...


def _preview(text: str, limit: int = 80) -> str:
    single = " ".join(text.splitlines()).strip()
    return single if len(single) <= limit else f"{single[:limit - 1]}…"


def run_agent(
    task: str,
    llm: LLM,
    *,
    tools: Mapping[str, ToolFn] | None = None,
    max_steps: int = MAX_STEPS,
    trace: TraceFn | None = None,
) -> str:
    """Exécute la boucle agent jusqu'à la réponse finale ou une erreur contrôlée."""
    if max_steps < 1:
        raise ValueError("max_steps doit être supérieur ou égal à 1.")

    available_tools = TOOLS if tools is None else tools
    messages: list[dict[str, str]] = [{"role": "user", "content": task}]

    def emit_trace(line: str) -> None:
        if trace is not None:
            trace(line)

    for step in range(1, max_steps + 1):
        raw = llm.complete([dict(msg) for msg in messages])
        if not isinstance(raw, str):
            emit_trace(f"[Step {step}] Erreur -> réponse non textuelle")
            return "Erreur : réponse du modèle illisible."

        try:
            decision = json.loads(raw)
        except json.JSONDecodeError:
            emit_trace(f"[Step {step}] Erreur -> JSON invalide")
            return "Erreur : réponse du modèle illisible."
        if not isinstance(decision, dict):
            emit_trace(f"[Step {step}] Erreur -> JSON non-objet")
            return "Erreur : réponse du modèle illisible."

        action = decision.get("action")

        if action == "final":
            answer = "" if decision.get("answer") is None else str(decision.get("answer"))
            emit_trace(f"[Step {step}] LLM -> final ({_preview(answer)})")
            return answer

        if action == "tool":
            name = decision.get("name")
            if not isinstance(name, str) or name not in available_tools:
                emit_trace(f"[Step {step}] Erreur -> outil inconnu ({name})")
                return f"Erreur : outil inconnu ({name})."

            raw_input = decision.get("input")
            tool_input = "" if raw_input is None else str(raw_input)
            emit_trace(f"[Step {step}] LLM -> tool: {name}({tool_input!r})")

            try:
                result = str(available_tools[name](tool_input))
            except Exception:
                emit_trace(f"[Step {step}] Erreur -> exception dans {name}")
                return f"Erreur : échec de l'outil ({name})."

            emit_trace(f"[Step {step}] Tool {name} -> {_preview(result)!r}")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "tool", "name": name, "content": result})
        else:
            emit_trace(f"[Step {step}] Erreur -> action inconnue ({action})")
            return "Erreur : action inconnue."

    emit_trace(f"[Step {max_steps}] Arrêt -> nombre maximal de pas atteint")
    return "Erreur : nombre maximal de pas atteint."