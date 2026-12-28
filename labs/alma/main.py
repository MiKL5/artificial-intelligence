"""ALMA (Agent Local Minimaliste et Auditable) — CLI, mode interactif et trace."""

from   collections.abc import Callable
from   pathlib         import Path
import re
import sys

from agent      import LLM, run_agent
from docs_store import (
    DocEntry,
    format_doc_results,
    query_docs,
    resolve_docs_dir,
)
from llm   import FakeLLM
from nlp   import match_any_word, strip_accents
from tools import build_tools, describe_capabilities

DEFAULT_TASK  = "Combien font 12 * 18 ?"
EXIT_COMMANDS = frozenset({"quitter", "quit", "exit", "q", "stop", "salut", "bye", "chao", "ciao"})
EXIT_PHRASES  = frozenset({"a bientot", "au revoir"})
HELP_COMMANDS = frozenset({"aide", "help", "?"})
READ_MORE_RE  = re.compile(r"^(?:(?:en\s+)?lire(?:\s+plus)?|suite|oui)(?:\s+(\d+))?$")
PROMPT        = "Vous ➜ "
USAGE         = (
    "ALMA — Agent Local Minimaliste et Auditable\n"
    "Utiliser : python3 main.py [options] [tâche]\n"
    "Sans tâche, lance une session interactive.\n\n"
    "Options :\n"
    "  -i, --interactive     Lance la session interactive\n"
    "  -v, --trace           Affiche la boucle d'appel d'outils étape par étape (--verbose)\n"
    "  --docs-dir <chemin>   Dossier Markdown à indexer (ou variable ALMA_DOCS_DIR)\n"
    "  --docs-url <url>      URL de base des liens rendus (ou variable ALMA_DOCS_URL)\n"
    "  --demo                Exécute la tâche de démonstration par défaut\n"
    "  -h, --help            Affiche cette aide\n\n"
    "Exemples :\n"
    "  python3 main.py\n"
    '  python3 main.py --trace "8 fois 9"\n'
    '  python3 main.py "division euclidienne de 9 par 5"\n'
    '  python3 main.py "docs: knn"'
)


def _format_full_doc(entry: DocEntry) -> str:
    return f"=== {entry.title} ===\n{entry.full_text}\n\nLien direct : {entry.url}"


def _parse_cli_args(args: list[str]) -> tuple[set[str], dict[str, str], list[str]]:
    """Extrait les options en tête sans casser les nombres négatifs (ex. -5 + 2)."""
    bool_flags  = {"-h", "--help", "-i", "--interactive", "-v", "--trace", "--verbose", "--demo"}
    value_flags = {"--docs-dir", "--docs-url"}
    flags:   set[str]       = set()
    options: dict[str, str] = {}
    idx = 0

    while idx < len(args):
        arg = args[idx]
        if arg in bool_flags:
            flags.add(arg)
            idx += 1
        elif arg in value_flags:
            if idx + 1 >= len(args):
                raise ValueError(f"Erreur : l'option {arg} attend une valeur.")
            options[arg] = args[idx + 1]
            idx += 2
        elif any(arg.startswith(f"{opt}=") for opt in value_flags):
            key, value = arg.split("=", 1)
            options[key] = value
            idx += 1
        else:
            break

    return flags, options, args[idx:]


def run_interactive(
    llm: LLM | None = None,
    *,
    trace: bool = False,
    docs_dir: Path | str | None = None,
    base_url: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    """Dialogue interactif : annonce les capacités, exécute les demandes et propose « lire plus »."""
    model = FakeLLM(docs_dir=docs_dir, base_url=base_url) if llm is None else llm
    emit = (lambda text: print(text, flush=True)) if output_fn is None else output_fn
    trace_enabled = trace
    last_docs: list[DocEntry] = []

    def interactive_search_docs(query: str) -> str:
        nonlocal last_docs
        if resolve_docs_dir(docs_dir) is None:
            last_docs = []
            return "Aucun dossier docs/ trouvé (définissez ALMA_DOCS_DIR ou --docs-dir)."
        last_docs = query_docs(query, docs_dir=docs_dir, base_url=base_url)
        return format_doc_results(last_docs, interactive_hint=True)

    session_tools = {
        **build_tools(docs_dir=docs_dir, base_url=base_url),
        "search_docs": interactive_search_docs,
    }

    emit(
        "Hello ! Je suis Alma (tapez « aide », « trace » pour activer/couper le détail de la boucle d'appel d'outils, "
        "ou « quitter »).\n"
        f"{describe_capabilities()}"
    )
    first_turn = True

    while True:
        question = (
            "Que puis-je faire ?"
            if first_turn
            else "Autre chose ? (ou « quitter »)"
        )
        emit(f"\nAlma ➜ {question}")

        try:
            raw = input_fn(PROMPT)
        except (EOFError, KeyboardInterrupt):
            emit("\nAlma ➜ Au revoir !")
            return

        task = raw.strip()
        if not task:
            emit("Alma ➜ Quelle est votre demande ? (ou « aide » / « quitter »)")
            continue

        normalized_task = re.sub(r"\s+", " ", strip_accents(task).rstrip("!.? "))
        if normalized_task in EXIT_PHRASES:
            emit("Alma ➜ Au revoir !")
            return

        words = task.split()
        if len(words) == 1:
            if match_any_word(task, EXIT_COMMANDS):
                emit("Alma ➜ Au revoir !")
                return
            if match_any_word(task, HELP_COMMANDS):
                emit(f"Alma ➜ {describe_capabilities()}\nTapez « quitter » pour arrêter.")
                first_turn = False
                continue
            if strip_accents(task) in ("trace", "verbose"):
                trace_enabled = not trace_enabled
                state = "activé" if trace_enabled else "désactivé"
                emit(f"Alma ➜ Mode trace {state}.")
                first_turn = False
                continue

        # Proposition « lire plus » après une recherche dans docs/
        read_more = READ_MORE_RE.match(strip_accents(task))
        if read_more and last_docs:
            index = int(read_more.group(1)) - 1 if read_more.group(1) else 0
            if 0 <= index < len(last_docs):
                emit(f"Alma ➜\n{_format_full_doc(last_docs[index])}")
            else:
                emit(f"Alma ➜ Choisissez un numéro entre 1 et {len(last_docs)}.")
            first_turn = False
            continue

        trace_fn = (lambda line: emit(f"  {line}")) if trace_enabled else None
        answer = run_agent(task, model, tools=session_tools, trace=trace_fn)
        emit(f"Alma ➜ {answer}")
        first_turn = False


def main(
    argv: list[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] | None = None,
) -> None:
    """Lance ALMA en commande unique ou en session interactive."""
    args = sys.argv[1:] if argv is None else argv
    emit = (lambda text: print(text, flush=True)) if output_fn is None else output_fn

    try:
        flags, options, rest = _parse_cli_args(args)
    except ValueError as err:
        emit(str(err))
        return

    trace_enabled = bool(flags & {"-v", "--trace", "--verbose"})
    trace_fn      = emit if trace_enabled else None
    docs_dir      = options.get("--docs-dir")
    base_url      = options.get("--docs-url")

    if flags & {"-h", "--help"}:
        emit(USAGE)
        return

    llm   = FakeLLM(docs_dir=docs_dir, base_url=base_url)
    tools = build_tools(docs_dir=docs_dir, base_url=base_url)

    if "--demo" in flags:
        emit(run_agent(DEFAULT_TASK, llm, tools=tools, trace=trace_fn))
        return
    if flags & {"-i", "--interactive"}:
        run_interactive(
            llm,
            trace=trace_enabled,
            docs_dir=docs_dir,
            base_url=base_url,
            input_fn=input_fn,
            output_fn=output_fn,
        )
        return

    task = " ".join(rest).strip()
    if not task:
        run_interactive(
            llm,
            trace=trace_enabled,
            docs_dir=docs_dir,
            base_url=base_url,
            input_fn=input_fn,
            output_fn=output_fn,
        )
        return

    emit(run_agent(task, llm, tools=tools, trace=trace_fn))


if __name__ == "__main__":
    main()
