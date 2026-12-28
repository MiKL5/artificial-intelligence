"""Outils exposés à l'agent : calculatrice AST sécurisée et recherche dans docs/."""

import ast
from   collections.abc import Callable
import math
import operator
from   pathlib import Path

from docs_store import (
    ENV_DOCS_DIR,
    ENV_DOCS_URL,
    format_doc_results,
    list_doc_categories,
    query_docs,
    resolve_docs_dir,
)

MAX_EXPRESSION_LENGTH = 200
MAX_AST_DEPTH         = 100
MAX_EXPONENT          = 100
MAX_FACTORIAL         = 100
MAX_ABS_VALUE         = 10**100

Number = int | float


# ── Calculatrice AST (sans eval, bornée anti-DoS) ───────────────────────────────


def _check_bounds(value: Number) -> Number:
    if isinstance(value, complex):
        raise ValueError("résultat complexe non pris en charge")
    if isinstance(value, float) and not math.isfinite(value):
        raise OverflowError("résultat hors limites")
    if abs(value) > MAX_ABS_VALUE:
        raise OverflowError("résultat hors limites")
    return value


def _safe_pow(base: Number, exp: Number) -> Number:
    if abs(exp) > MAX_EXPONENT:
        raise OverflowError("exposant trop grand")
    if base == 0 and exp < 0:
        raise ZeroDivisionError("division par zéro")
    if base < 0 and not float(exp).is_integer():
        raise ValueError("puissance fractionnaire d'un nombre négatif")
    return _check_bounds(base**exp)


def _safe_sqrt(value: Number) -> float:
    if value < 0:
        raise ValueError("racine carrée d'un nombre négatif")
    return math.sqrt(value)


def _safe_round(*args: Number) -> Number:
    if len(args) == 1:
        return round(args[0])
    if len(args) == 2 and type(args[1]) is int and abs(args[1]) <= 50:
        return round(args[0], args[1])
    raise ValueError("arguments invalides pour round")


def _safe_factorial(value: Number) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("la factorielle attend un entier positif ou nul")
    if value > MAX_FACTORIAL:
        raise OverflowError("factorielle hors limites")
    return _check_bounds(math.factorial(value))


_BINARY_OPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, tuple[int, int, Callable[..., Number]]] = {
    "sqrt":      (1, 1, _safe_sqrt),
    "abs":       (1, 1, abs),
    "round":     (1, 2, _safe_round),
    "factorial": (1, 1, _safe_factorial),
}


def _evaluate(node: ast.AST, depth: int = 0) -> Number:
    """Évalue récursivement un arbre arithmétique sur liste blanche."""
    if depth > MAX_AST_DEPTH:
        raise ValueError("expression trop imbriquée")
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check_bounds(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        op = _BINARY_OPS[type(node.op)]
        return _check_bounds(op(_evaluate(node.left, depth + 1), _evaluate(node.right, depth + 1)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        op = _UNARY_OPS[type(node.op)]
        return _check_bounds(op(_evaluate(node.operand, depth + 1)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
        and node.func.id in _SAFE_FUNCS
    ):
        min_a, max_a, fn = _SAFE_FUNCS[node.func.id]
        if min_a <= len(node.args) <= max_a:
            args = [_evaluate(arg, depth + 1) for arg in node.args]
            return _check_bounds(fn(*args))
    raise ValueError("expression non autorisée")


def _evaluate_divmod(call: ast.Call) -> str:
    """Division euclidienne mathématique (0 <= reste < |diviseur|)."""
    if call.keywords or len(call.args) != 2:
        raise ValueError("divmod attend deux arguments")
    dividend, divisor = _evaluate(call.args[0], 1), _evaluate(call.args[1], 1)
    if type(dividend) is not int or type(divisor) is not int:
        return "Erreur : la division euclidienne attend deux entiers."
    if divisor == 0:
        raise ZeroDivisionError("division par zéro")
    quotient, remainder = divmod(dividend, divisor)
    if remainder < 0:
        quotient += 1
        remainder -= divisor
    return f"quotient = {quotient}, reste = {remainder} ({dividend} = {divisor} × {quotient} + {remainder})"


def calculator(expression: str) -> str:
    """Calcule une expression arithmétique sans jamais utiliser eval."""
    if not isinstance(expression, str):
        return "Erreur : expression invalide ou non autorisée."
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return "Erreur : expression trop longue."
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if (
            isinstance(tree.body, ast.Call)
            and isinstance(tree.body.func, ast.Name)
            and tree.body.func.id == "divmod"
        ):
            return _evaluate_divmod(tree.body)
        return str(_evaluate(tree))
    except ZeroDivisionError:
        return "Erreur : division par zéro."
    except OverflowError:
        return "Erreur : résultat hors limites."
    except (SyntaxError, ValueError, RecursionError):
        return "Erreur : expression invalide ou non autorisée."


# ── Recherche documentaire dans docs/ ───────────────────────────────────────────


def search_docs(
    query: str,
    *,
    docs_dir: Path | str | None = None,
    base_url: str | None        = None,
) -> str:
    """Interroge docs/ et renvoie les extraits (3 lignes) avec leurs liens directs."""
    if resolve_docs_dir(docs_dir) is None:
        return "Aucun dossier docs/ trouvé (définissez ALMA_DOCS_DIR ou --docs-dir)."
    entries = query_docs(query, docs_dir=docs_dir, base_url=base_url)
    return format_doc_results(entries)


def build_tools(
    *,
    docs_dir: Path | str | None = None,
    base_url: str | None        = None,
) -> dict[str, Callable[[str], str]]:
    """Construit le registre d'outils lié à une source documentaire explicite."""
    return {
        "calculator":  calculator,
        "search_docs": lambda query: search_docs(query, docs_dir=docs_dir, base_url=base_url),
    }


def describe_capabilities() -> str:
    """Résume ce qu'ALMA sait faire."""
    return (
        "Voici ce que je sais faire :\n"
        "➜ Calculs (en chiffres ou en français, avec tolérance aux fautes courantes) : "
        "addition (+, plus, et, &), soustraction (-, moins), multiplication (*, fois, multiplier),\n"
        "division (/), division euclidienne, quotient entier (//), reste / modulo (%), puissance (^, **, carré, cube), "
        "racine carrée, valeur absolue et factorielle.\n"
        "➜ Interroger la documentation locale (dossier docs/) : « docs: <mots-clés> », « docs <mots-clés> » "
        "(e.g. « docs: knn ») ou « docs » pour lister les rubriques."
    )


TOOLS: dict[str, Callable[[str], str]] = {
    "calculator": calculator,
    "search_docs": search_docs,
}

__all__ = [
    "ENV_DOCS_DIR",
    "ENV_DOCS_URL",
    "MAX_EXPRESSION_LENGTH",
    "TOOLS",
    "build_tools",
    "calculator",
    "describe_capabilities",
    "list_doc_categories",
    "search_docs",
]