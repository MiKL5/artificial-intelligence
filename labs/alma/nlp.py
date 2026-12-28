"""Normalisation du français, tolérance aux fautes et traduction mathématique."""

from   collections.abc import Iterable
import re
import unicodedata

# ── Correction ciblée des fautes courantes (sans faux positifs sur mots courts) ──

_SPELLING_CORRECTIONS: dict[str, str] = {
    # Nombres
    "zerro": "zero", "zeros": "zero", "unn": "un",
    "deu": "deux", "deus": "deux", "troi": "trois", "troix": "trois",
    "quattre": "quatre", "katre": "quatre", "catre": "quatre", "quatr": "quatre",
    "cink": "cinq", "cinque": "cinq", "sink": "cinq",
    "sis": "six", "siss": "six", "set": "sept", "septt": "sept",
    "huite": "huit", "uit": "huit", "neuff": "neuf",
    "dis": "dix", "dixx": "dix", "onz": "onze", "onse": "onze",
    "douz": "douze", "douse": "douze",
    "traize": "treize", "treise": "treize", "treze": "treize", "traze": "treize",
    "katorze": "quatorze", "catorze": "quatorze", "quatorse": "quatorze",
    "kinze": "quinze", "quinse": "quinze", "quainze": "quinze",
    "saize": "seize", "seise": "seize", "seze": "seize",
    "vint": "vingt", "ving": "vingt", "vingts": "vingt", "vints": "vingt",
    "trante": "trente", "trent": "trente",
    "karante": "quarante", "carante": "quarante", "quarant": "quarante",
    "cincante": "cinquante", "cinquant": "cinquante", "sinkante": "cinquante",
    "soisante": "soixante", "soissante": "soixante", "soixant": "soixante",
    "cents": "cent", "cen": "cent",
    "milles": "mille", "mil": "mille", "mile": "mille",
    "millions": "million", "milion": "million", "milions": "million",
    "milliards": "milliard", "miliard": "milliard", "miliards": "milliard",
    "virgul": "virgule", "virgules": "virgule",
    # Opérateurs et termes mathématiques
    "plu": "plus", "pluss": "plus", "moin": "moins", "moims": "moins",
    "foi": "fois", "foix": "fois",
    "multipliee": "multiplie", "multipliees": "multiplie", "multiplier": "multiplie",
    "multipli": "multiplie", "mutliplie": "multiplie", "mutliplier": "multiplie",
    "divisee": "divise", "divisees": "divise", "diviser": "divise",
    "divizer": "divise", "divize": "divise",
    "divison": "division", "divizion": "division", "divission": "division",
    "euclidiene": "euclidienne", "euclidenne": "euclidienne",
    "euclydienne": "euclidienne", "euclydiene": "euclidienne", "euclidien": "euclidienne",
    "euclidienement": "euclidiennement", "euclydiennement": "euclidiennement",
    "euclidiement": "euclidiennement",
    "quotion": "quotient", "quotiant": "quotient", "quotien": "quotient",
    "rest": "reste", "restes": "reste",
    "modullo": "modulo", "modulot": "modulo",
    "puisance": "puissance", "puissanse": "puissance", "puissence": "puissance",
    "expossant": "exposant", "expozant": "exposant",
    "care": "carre", "caree": "carre", "carree": "carre", "carrer": "carre", "carres": "carre",
    "cubes": "cube",
    "rassine": "racine", "racinne": "racine", "racines": "racine",
    "absolu": "absolue", "absolut": "absolue",
    "factoriel": "factorielle", "factoriele": "factorielle", "factoreille": "factorielle",
    "some": "somme",
    "diference": "difference", "differance": "difference", "diferance": "difference",
    "produi": "produit", "produis": "produit",
    "ajouter": "ajoute", "additionne": "ajoute", "additionner": "ajoute",
    "aditionne": "ajoute", "adition": "addition",
}

_LONG_MATH_KEYWORDS: tuple[str, ...] = (
    "euclidiennement", "euclidienne", "entierement", "factorielle", "additionner",
    "soustraire", "multiplier", "difference", "cinquante", "puissance", "soixante",
    "quarante", "quatorze", "quotient", "division", "exposant", "addition",
    "multiplie", "absolue", "virgule", "produit", "entiere", "milliard",
    "million", "modulo", "racine",
)

_UNITS = {
    "zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
    "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
}
_TEENS = {
    "dix": 10, "onze": 11, "douze": 12, "treize": 13,
    "quatorze": 14, "quinze": 15, "seize": 16,
}
_TENS = {
    "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50,
    "soixante": 60, "septante": 70, "huitante": 80, "octante": 80, "nonante": 90,
}
_SCALES = {"cent": 100, "mille": 1_000, "million": 1_000_000, "milliard": 1_000_000_000}
_NUMBER_WORDS = frozenset(_UNITS) | frozenset(_TEENS) | frozenset(_TENS) | frozenset(_SCALES)

STOPWORDS = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "de", "du", "d", "l",
        "a", "au", "aux", "en", "et", "sur", "pour", "dans", "est", "qu", "que",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ]+(?:-[a-zA-ZÀ-ÿ]+)*|\d+(?:\.\d+)?|\s+|[^\w\s]")
_ATOM_EXPR = r"(?:[+\-]\s*)?(?:\([^()]+\)|\d+(?:\.\d+)?)"
_ARG_EXPR = rf"{_ATOM_EXPR}(?:\s*[+\-*/]\s*{_ATOM_EXPR})*"

_DOCS_LIST_RE = re.compile(
    r"^(?:(?:liste|affiche|montre|quelles?\s+sont)\s+(?:toute?s?\s+)?(?:les\s+|la\s+)?)?"
    r"(?:docs?|dosc|doks|docc|documentation)\s*\??$"
)
_DOCS_COLON_RE = re.compile(r"^(?:docs?|dosc|doks|docc|documentation)\s*:\s*(.*)$")
_DOCS_SPACE_RE = re.compile(
    r"^(?:(?:cherche|trouve|affiche|montre|voir)\s+(?:dans\s+(?:les\s+|la\s+)?)?)?"
    r"(?:docs?|dosc|doks|docc|documentation)\s+(?:(?:sur|de|du|a\s+propos\s+de)\s+)?(.+)$"
)


# ── Utilitaires texte et distance d'édition ─────────────────────────────────────


def strip_accents(text: str) -> str:
    """Supprime les accents et met en minuscules."""
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def damerau_levenshtein(source: str, target: str) -> int:
    """Distance de Damerau-Levenshtein (insertions, suppressions, substitutions, transpositions)."""
    if source == target:
        return 0
    len_s, len_t = len(source), len(target)
    if not len_s or not len_t:
        return len_s or len_t

    dp = [[0] * (len_t + 1) for _ in range(len_s + 1)]
    for i in range(len_s + 1):
        dp[i][0] = i
    for j in range(len_t + 1):
        dp[0][j] = j

    for i in range(1, len_s + 1):
        for j in range(1, len_t + 1):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if (
                i > 1
                and j > 1
                and source[i - 1] == target[j - 2]
                and source[i - 2] == target[j - 1]
            ):
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[len_s][len_t]


def match_any_word(word: str, candidates: Iterable[str]) -> bool:
    """Vérifie si un mot correspond (avec tolérance aux fautes) à l'un des candidats."""
    clean = strip_accents(word)
    threshold = 0 if len(clean) <= 2 else (1 if len(clean) <= 5 else 2)
    for candidate in candidates:
        c = strip_accents(candidate)
        if clean == c:
            return True
        if threshold > 0 and abs(len(clean) - len(c)) <= threshold:
            if damerau_levenshtein(clean, c) <= threshold:
                return True
    return False


# ── Intention documentaire (`docs`) ─────────────────────────────────────────────


def parse_docs_intent(text: str) -> tuple[str, str] | None:
    """Détecte une commande `docs` -> ('list', '') ou ('search', mots_cles)."""
    normalized = strip_accents(text.strip())
    if not normalized:
        return None
    if _DOCS_LIST_RE.match(normalized):
        return ("list", "")
    colon = _DOCS_COLON_RE.match(normalized)
    if colon:
        return ("search", colon.group(1).strip().rstrip("?!. "))
    spaced = _DOCS_SPACE_RE.match(normalized)
    if spaced:
        return ("search", spaced.group(1).strip().rstrip("?!. "))
    return None


# ── Conversion des nombres et opérations écrits en français ─────────────────────


def _normalize_math_word(word: str) -> str:
    clean = strip_accents(word)
    if clean in _SPELLING_CORRECTIONS:
        return _SPELLING_CORRECTIONS[clean]
    if clean in _NUMBER_WORDS or len(clean) < 6:
        return clean

    best_keyword = clean
    best_dist = 2 if len(clean) >= 7 else 1
    for keyword in _LONG_MATH_KEYWORDS:
        if abs(len(clean) - len(keyword)) > best_dist:
            continue
        dist = damerau_levenshtein(clean, keyword)
        if dist <= best_dist:
            best_dist = dist
            best_keyword = keyword
            if dist == 0:
                break
    return best_keyword


def _can_add_value(current: int, word: str, prev_word: str | None) -> bool:
    if word == "zero":
        return current == 0 and prev_word is None
    if word in _UNITS:
        rem = current % 100
        return (
            rem in (0, 20, 30, 40, 50, 60, 70, 80, 90)
            or (prev_word == "dix" and _UNITS[word] in (7, 8, 9))
        )
    if word in _TEENS:
        return current % 100 in (0, 60, 80)
    if word in _TENS:
        return current % 100 == 0
    return True


def _parse_int_words(words: list[str]) -> tuple[int, int] | None:
    """Parse le plus long entier français valide en tête de `words` -> (valeur, nb_mots)."""
    total = current = idx = consumed = 0
    prev_word: str | None = None
    has_number = False

    while idx < len(words):
        word = words[idx]
        if word == "et":
            if (
                has_number
                and idx + 1 < len(words)
                and words[idx + 1] in ("un", "une", "onze")
                and current % 100 in (20, 30, 40, 50, 60, 70)
            ):
                idx += 1
                continue
            break

        if (
            word == "quatre"
            and idx + 1 < len(words)
            and words[idx + 1] == "vingt"
            and current % 100 == 0
        ):
            current += 80
            idx += 2
            consumed, prev_word, has_number = idx, "quatre-vingt", True
            continue

        if word in _UNITS or word in _TEENS or word in _TENS:
            if not _can_add_value(current, word, prev_word):
                break
            current += (_UNITS | _TEENS | _TENS)[word]
            idx += 1
            consumed, prev_word, has_number = idx, word, True
        elif word == "cent":
            if current == 0:
                current = 100
            elif current < 10:
                current *= 100
            else:
                break
            idx += 1
            consumed, prev_word, has_number = idx, "cent", True
        elif word in ("mille", "million", "milliard"):
            if word == "mille" and total >= 1_000 and total % 1_000_000 != 0:
                break
            total += (current or 1) * _SCALES[word]
            current = 0
            idx += 1
            consumed, prev_word, has_number = idx, word, True
        else:
            break

    return (total + current, consumed) if has_number else None


def _collect_number_run(expanded: list[tuple[str, bool]], start: int) -> tuple[list[str], list[int]]:
    words: list[str] = []
    positions: list[int] = []
    j = start
    while j < len(expanded):
        tok, is_word = expanded[j]
        if is_word and (tok in _NUMBER_WORDS or tok == "et"):
            words.append(tok)
            positions.append(j)
            j += 1
            if j < len(expanded) and expanded[j][0].isspace():
                j += 1
        else:
            break
    return words, positions


def _replace_french_numbers(text: str) -> str:
    """Remplace les nombres écrits en français (entiers et décimaux) par des chiffres."""
    expanded: list[tuple[str, bool]] = []
    for tok in _TOKEN_RE.findall(text):
        if "-" in tok and any(ch.isalpha() for ch in tok):
            norm_parts = [_normalize_math_word(p) for p in tok.split("-")]
            if all(p in _NUMBER_WORDS or p == "et" for p in norm_parts):
                for idx, part in enumerate(norm_parts):
                    if idx > 0:
                        expanded.append((" ", False))
                    expanded.append((part, True))
                continue
        expanded.append((_normalize_math_word(tok), True) if tok[0].isalpha() else (tok, False))

    out: list[str] = []
    i, n = 0, len(expanded)
    while i < n:
        tok, is_word = expanded[i]
        if is_word and tok in _NUMBER_WORDS:
            words, positions = _collect_number_run(expanded, i)
            parsed = _parse_int_words(words)
            if parsed is not None:
                value, count = parsed
                last_pos = positions[count - 1]
                frac_str: str | None = None

                probe = last_pos + 1
                if probe < n and expanded[probe][0].isspace():
                    probe += 1
                if probe < n and expanded[probe] == ("virgule", True):
                    probe += 1
                    if probe < n and expanded[probe][0].isspace():
                        probe += 1
                    zeros = ""
                    while probe < n and expanded[probe] == ("zero", True):
                        zeros += "0"
                        probe += 1
                        if probe < n and expanded[probe][0].isspace():
                            probe += 1
                    if probe < n and expanded[probe][0].isdigit():
                        frac_str, last_pos = zeros + expanded[probe][0], probe
                    elif probe < n and expanded[probe][1] and expanded[probe][0] in _NUMBER_WORDS:
                        f_words, f_pos = _collect_number_run(expanded, probe)
                        f_parsed = _parse_int_words(f_words)
                        if f_parsed is not None:
                            frac_str = zeros + str(f_parsed[0])
                            last_pos = f_pos[f_parsed[1] - 1]
                    elif zeros:
                        frac_str = zeros
                        last_pos = probe - 1
                        while last_pos > positions[count - 1] and expanded[last_pos][0].isspace():
                            last_pos -= 1

                out.append(f"{value}.{frac_str}" if frac_str is not None else str(value))
                i = last_pos + 1
                continue
        out.append(tok)
        i += 1
    return "".join(out)


def normalize_french_math(text: str) -> str:
    """Convertit une requête en français (avec fautes courantes) en expression arithmétique."""
    work = (
        text.replace("×", " * ")
        .replace("÷", " / ")
        .replace("−", "-")
        .replace("²", " ** 2 ")
        .replace("³", " ** 3 ")
    )
    work = re.sub(r"√\s*\(([^()]+)\)", r" sqrt(\1) ", work)
    work = re.sub(r"√\s*(\d+(?:[.,]\d+)?)", r" sqrt(\1) ", work)
    work = re.sub(r"(\d),(\d)", r"\1.\2", work).replace("^", " ** ")

    work = _replace_french_numbers(work)
    work = re.sub(r"(\d+)\s+virgule\s+(\d+)", r"\1.\2", work)
    work = re.sub(r"\b(\d+)!(?!=)", r"factorial(\1)", work)

    # Opérateurs infixes (sauf "et"/"&", traités après les formes préfixes)
    work = re.sub(r"\bmultiplie\s+par\b", "*", work)
    work = re.sub(r"(?<=[\d)])\s+multiplie\s+(?=[\d(+\-])", " * ", work)
    work = re.sub(r"\bdivise\s+euclidiennement\s+par\b", " __EUCLID__ ", work)
    work = re.sub(r"\bdivise\s+entierement\s+par\b", "//", work)
    work = re.sub(r"\bdivise\s+par\b", "/", work)
    work = re.sub(r"\bajoute\s+a\b", "+", work)
    work = re.sub(r"\bplus\b", "+", work)
    work = re.sub(r"\bmoins\b", "-", work)
    work = re.sub(r"\bfois\b", "*", work)
    work = re.sub(r"\b(?:modulo|mod)\b", "%", work)
    work = re.sub(r"\b(?:puissance|exposant)\b", "**", work)
    work = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(+\-])", " * ", work)
    work = re.sub(r"(?<=[\d)])\s+sur\s+(?=[\d(+\-])", " / ", work)
    work = re.sub(r"(?<=[\d)])\s+div\s+(?=[\d(+\-])", " // ", work)

    # Formes unaires
    if "au carre" in work:
        work = re.sub(rf"({_ATOM_EXPR})\s+au\s+carre\b", r"(\1) ** 2", work)
    if "au cube" in work:
        work = re.sub(rf"({_ATOM_EXPR})\s+au\s+cube\b", r"(\1) ** 3", work)
    work = re.sub(rf"\bracine(?:\s+carre)?\s+(?:de\s+)?({_ATOM_EXPR})", r"sqrt(\1)", work)
    work = re.sub(rf"\bcarre\s+(?:de\s+)?({_ATOM_EXPR})", r"(\1) ** 2", work)
    work = re.sub(rf"\bcube\s+(?:de\s+)?({_ATOM_EXPR})", r"(\1) ** 3", work)
    work = re.sub(rf"\bvaleur\s+absolue\s+(?:de\s+)?({_ATOM_EXPR})", r"abs(\1)", work)
    work = re.sub(rf"\bfactorielle\s+(?:de\s+)?({_ATOM_EXPR})", r"factorial(\1)", work)

    # Division euclidienne, quotient, reste et formes préfixes
    if "__EUCLID__" in work:
        work = re.sub(rf"({_ARG_EXPR})\s*__EUCLID__\s*({_ARG_EXPR})", r"divmod(\1, \2)", work)
    if "euclidienne" in work or "quotient" in work:
        work = re.sub(
            rf"\b(?:division\s+euclidienne|quotient\s+et\s+reste(?:\s+de\s+la\s+division(?:\s+euclidienne)?)?)\s+(?:de\s+)?({_ARG_EXPR})\s+(?:par|/)\s+({_ARG_EXPR})",
            r"divmod(\1, \2)",
            work,
        )
    if "divmod" in work:
        work = re.sub(rf"\bdivmod\s+({_ATOM_EXPR})\s+({_ATOM_EXPR})", r"divmod(\1, \2)", work)
    if "quotient" in work or "entiere" in work:
        work = re.sub(
            rf"\b(?:quotient(?:\s+entier)?|division\s+entiere)\s+(?:de\s+(?:la\s+division\s+de\s+)?)?({_ARG_EXPR})\s+par\s+({_ARG_EXPR})",
            r"(\1) // (\2)",
            work,
        )
    if "reste" in work:
        work = re.sub(
            rf"\breste\s+(?:de\s+(?:la\s+division(?:\s+euclidienne)?\s+de\s+)?|de\s+)({_ARG_EXPR})\s+par\s+({_ARG_EXPR})",
            r"(\1) % (\2)",
            work,
        )
    if "somme" in work:
        work = re.sub(rf"\bsomme\s+de\s+({_ARG_EXPR})\s+et\s+(?:de\s+)?({_ARG_EXPR})", r"(\1) + (\2)", work)
    if "difference" in work:
        work = re.sub(
            rf"\bdifference\s+(?:entre|de)\s+({_ARG_EXPR})\s+et\s+(?:de\s+)?({_ARG_EXPR})",
            r"(\1) - (\2)",
            work,
        )
    if "produit" in work:
        work = re.sub(
            rf"\bproduit\s+de\s+({_ARG_EXPR})\s+(?:et|par)\s+(?:de\s+)?({_ARG_EXPR})",
            r"(\1) * (\2)",
            work,
        )
    if "multiplie" in work:
        work = re.sub(
            rf"(?<![\d)])\bmultiplie\s+({_ARG_EXPR})\s+(?:par|et)\s+(?:de\s+)?({_ARG_EXPR})",
            r"(\1) * (\2)",
            work,
        )

    # "et" / "&" entre nombres vaut addition ("2 et 2", "1et1", "4&4", "3 et 3 font 6")
    return re.sub(r"(?<=[\d)])\s*(?:et|&)\s*(?=[\d(+\-])", " + ", work)
