"""Indexation et recherche locale dans les fiches Markdown d'un dossier docs/."""

from   dataclasses  import dataclass
from   functools    import lru_cache
import math
import os
from   pathlib      import Path
import re
import textwrap
import unicodedata
from   urllib.parse import quote

from nlp import STOPWORDS, damerau_levenshtein, strip_accents

ENV_DOCS_DIR  = "ALMA_DOCS_DIR"
ENV_DOCS_URL  = "ALMA_DOCS_URL"
MAX_RESULTS   = 3
EXCERPT_LINES = 3
EXCERPT_WIDTH = 90

_WORD_RE      = re.compile(r"[a-z0-9]+")
_CAMEL_RE     = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HTML_TAG_RE  = re.compile(r"<[^>]+>")
_MD_IMAGE_RE  = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK_RE   = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_STYLE_RE  = re.compile(r"[*_`]+")
_RULE_RE      = re.compile(r"^[-_*]{3,}\s*$")
_TOC_ITEM_RE  = re.compile(r"^(?:[-*+]\s+|\d+(?:\.\d+)*\.?\s+).*\[[^\]]+\]\([^)]+\)")
_PURE_LINK_RE = re.compile(r"^(?:\[[^\]]+\]\([^)]+\)\s*)+$")
_REMOTE_RE    = re.compile(r'\[remote\s+"origin"\][^\[]*?url\s*=\s*(\S+)', re.DOTALL)
_GITHUB_RE    = re.compile(
    r"^(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)([^/]+/[^/\s]+?)(?:\.git)?/?$"
)


@dataclass(frozen=True)
class DocEntry:
    """Fiche Markdown indexée avec extrait de 3 lignes et lien direct rendu."""

    title:             str
    rel_dir:           str
    url:               str
    excerpt:           str
    full_text:         str
    title_words: tuple[str, ...]
    path_words:  tuple[str, ...]
    body_words:  tuple[str, ...]
    norm_title:        str
    norm_path:         str
    norm_body:         str


# ── Résolution autonome du dossier docs/ et de son URL (aucun couplage en dur) ──


def _find_git_root(start: Path) -> Path | None:
    for parent in (start, *start.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _read_git_dir(git_root: Path) -> Path | None:
    dot_git = git_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        content = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        if content.startswith("gitdir:"):
            target = Path(content.split(":", 1)[1].strip())
            return target if target.is_absolute() else (git_root / target).resolve()
    return None


def _detect_github_docs_url(docs_dir: Path) -> str | None:
    """Déduit l'URL GitHub rendue depuis .git/config + .git/HEAD, sans URL codée en dur."""
    git_root = _find_git_root(docs_dir)
    if git_root is None:
        return None
    try:
        rel_docs = docs_dir.resolve().relative_to(git_root.resolve())
    except ValueError:
        return None

    git_dir = _read_git_dir(git_root)
    if git_dir is None:
        return None

    config_path = git_dir / "config"
    if not config_path.is_file():
        return None
    remote_match = _REMOTE_RE.search(config_path.read_text(encoding="utf-8", errors="replace"))
    if not remote_match:
        return None

    gh_match = _GITHUB_RE.match(remote_match.group(1).strip())
    if not gh_match:
        return None
    repo_slug = gh_match.group(1)

    branch = "main"
    head_path = git_dir / "HEAD"
    if head_path.is_file():
        head = head_path.read_text(encoding="utf-8", errors="replace").strip()
        if head.startswith("ref: refs/heads/"):
            branch = head.removeprefix("ref: refs/heads/").strip() or "main"

    encoded_parts = [quote(unicodedata.normalize("NFC", part), safe="") for part in rel_docs.parts]
    suffix = f"/{'/'.join(encoded_parts)}" if encoded_parts else ""
    return f"https://github.com/{repo_slug}/tree/{quote(branch, safe='')}{suffix}"


def resolve_docs_dir(docs_dir: Path | str | None = None) -> Path | None:
    """Résout le dossier docs/ : argument > ALMA_DOCS_DIR > découverte locale (./docs puis parents)."""
    if docs_dir is not None:
        resolved = Path(docs_dir).expanduser().resolve()
        return resolved if resolved.is_dir() else None

    env_dir = os.environ.get(ENV_DOCS_DIR, "").strip()
    if env_dir:
        resolved = Path(env_dir).expanduser().resolve()
        return resolved if resolved.is_dir() else None

    project_dir = Path(__file__).resolve().parent
    for depth, parent in enumerate((project_dir, *project_dir.parents)):
        candidate = parent / "docs"
        if candidate.is_dir():
            return candidate.resolve()
        if (parent / ".git").exists() or depth >= 3:
            break
    return None


def resolve_docs_base_url(
    docs_dir: Path | None,
    base_url: str | None = None,
) -> str | None:
    """Résout l'URL de base : argument > ALMA_DOCS_URL > détection .git."""
    if base_url is not None:
        cleaned = base_url.strip().rstrip("/")
        return cleaned or None

    env_url = os.environ.get(ENV_DOCS_URL, "").strip().rstrip("/")
    if env_url:
        return env_url

    if docs_dir is None:
        return None
    return _detect_github_docs_url(docs_dir)


# ── Extraction Markdown et liens directs ────────────────────────────────────────


def _clean_inline_markdown(text: str) -> str:
    """Retire le balisage Markdown/HTML pour obtenir du texte lisible en terminal."""
    text = _MD_IMAGE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MD_STYLE_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_title(lines: list[str], fallback: str) -> str:
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("#"):
            title = _clean_inline_markdown(stripped.lstrip("#").strip())
            if title:
                return title
    return fallback


def _is_non_prose_line(stripped: str) -> bool:
    if not stripped:
        return True
    if stripped.startswith(("#", ">", "|", "```", "~~~")):
        return True
    if _RULE_RE.match(stripped) or _TOC_ITEM_RE.match(stripped) or _PURE_LINK_RE.match(stripped):
        return True
    if stripped.startswith("<") and not _clean_inline_markdown(stripped):
        return True
    return False


def _extract_first_paragraph(lines: list[str]) -> str:
    """Extrait les 3 premières lignes (wrappées) du premier paragraphe hors titres."""
    paragraph_lines: list[str] = []
    in_code_block = False

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            if paragraph_lines:
                break
            continue
        if in_code_block:
            continue

        if _is_non_prose_line(stripped):
            if paragraph_lines:
                break
            continue

        if "<br><br>" in stripped.lower():
            head = re.split(r"<br\s*/?>\s*<br\s*/?>", stripped, maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = _clean_inline_markdown(head)
            if cleaned:
                paragraph_lines.append(cleaned)
            break

        cleaned = _clean_inline_markdown(stripped)
        if not cleaned:
            if paragraph_lines:
                break
            continue
        paragraph_lines.append(cleaned)

    if not paragraph_lines:
        return "(Aucun résumé textuel disponible.)"

    wrapped: list[str] = []
    for line in paragraph_lines:
        wrapped.extend(textwrap.wrap(line, width=EXCERPT_WIDTH) or [line])

    if len(wrapped) > EXCERPT_LINES:
        clipped = wrapped[:EXCERPT_LINES]
        clipped[-1] = clipped[-1].rstrip(" ,;:") + "…"
        return "\n".join(clipped)
    return "\n".join(wrapped)


def _extract_readable_body(lines: list[str]) -> str:
    """Nettoie le contenu complet d'une fiche pour l'option « lire plus »."""
    cleaned_lines: list[str] = []
    in_code_block = False

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            continue
        if in_code_block or _RULE_RE.match(stripped):
            continue
        if not stripped:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if stripped.startswith("#"):
            heading = _clean_inline_markdown(stripped.lstrip("#").strip())
            if heading:
                cleaned_lines.append(heading.upper())
            continue
        text = _clean_inline_markdown(stripped.lstrip(">").strip())
        if text:
            cleaned_lines.append(text)

    return "\n".join(cleaned_lines).strip()


def _build_direct_url(rel_dir: str, base_url: str | None) -> str:
    """Construit le lien direct vers le dossier rendu (sans extension .md)."""
    if not rel_dir or rel_dir == ".":
        return base_url.rstrip("/") if base_url else "docs"
    if not base_url:
        return f"docs/{rel_dir}"
    segments = [
        quote(unicodedata.normalize("NFC", part), safe="")
        for part in Path(rel_dir).parts
    ]
    return f"{base_url.rstrip('/')}/{'/'.join(segments)}"


# ── Indexation et recherche pondérée ────────────────────────────────────────────


@lru_cache(maxsize=8)
def load_docs_index(
    docs_dir: Path,
    base_url: str | None = None,
) -> tuple[DocEntry, ...]:
    """Charge et met en cache toutes les fiches Markdown du dossier `docs_dir`."""
    root = docs_dir.resolve()
    if not root.is_dir():
        return ()

    entries: list[DocEntry] = []
    for path in sorted(root.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.parent == root and path.name.lower() == "readme.md":
            continue

        rel_dir = path.parent.relative_to(root).as_posix()
        rel_display = (
            rel_dir
            if path.name.lower() == "readme.md"
            else path.relative_to(root).with_suffix("").as_posix()
        )
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()

        title = _extract_title(lines, fallback=path.parent.name)
        excerpt = _extract_first_paragraph(lines)
        full_text = _extract_readable_body(lines)
        url = _build_direct_url(rel_dir, base_url)

        norm_title = strip_accents(title)
        split_path = _CAMEL_RE.sub(" ", rel_display).replace("/", " ").replace("_", " ").replace("-", " ")
        norm_path = strip_accents(split_path)
        norm_body = strip_accents(full_text)

        entries.append(
            DocEntry(
                title=title,
                rel_dir=rel_dir,
                url=url,
                excerpt=excerpt,
                full_text=full_text,
                title_words=tuple(dict.fromkeys(_WORD_RE.findall(norm_title))),
                path_words=tuple(dict.fromkeys(_WORD_RE.findall(norm_path))),
                body_words=tuple(dict.fromkeys(_WORD_RE.findall(norm_body))),
                norm_title=norm_title,
                norm_path=norm_path,
                norm_body=norm_body,
            )
        )
    return tuple(entries)


def _fuzzy_threshold(word_len: int) -> int:
    if word_len <= 4:
        return 0
    if word_len <= 6:
        return 1
    return 2


def _word_match_strength(q_word: str, vocab: tuple[str, ...]) -> float:
    """Retourne la force de correspondance d'un mot-clé (0.0 à 1.0) sans faux positifs d'acronymes."""
    if q_word in vocab:
        return 1.0
    if len(q_word) >= 4:
        for candidate in vocab:
            if candidate.startswith(q_word) or (len(candidate) >= 5 and q_word.startswith(candidate)):
                return 0.85
    threshold = _fuzzy_threshold(len(q_word))
    if threshold > 0:
        for candidate in vocab:
            if abs(len(q_word) - len(candidate)) <= threshold:
                if damerau_levenshtein(q_word, candidate) <= threshold:
                    return 0.45
    return 0.0


def query_docs(
    query: str,
    *,
    docs_dir: Path | str | None = None,
    base_url: str | None = None,
    limit: int = MAX_RESULTS,
) -> list[DocEntry]:
    """Retourne les fiches les plus pertinentes pour `query` (avec tolérance aux fautes)."""
    if not isinstance(query, str):
        return []
    norm_query = strip_accents(query.strip())
    if not norm_query:
        return []

    raw_words = _WORD_RE.findall(norm_query)
    keywords = [w for w in raw_words if w not in STOPWORDS] or raw_words
    if not keywords:
        return []

    resolved_dir = resolve_docs_dir(docs_dir)
    if resolved_dir is None:
        return []
    resolved_url = resolve_docs_base_url(resolved_dir, base_url)
    entries = load_docs_index(resolved_dir, resolved_url)
    if not entries:
        return []

    total_docs = len(entries)
    doc_freq = {
        kw: sum(
            1
            for e in entries
            if kw in e.title_words or kw in e.path_words or kw in e.body_words
        )
        for kw in keywords
    }
    phrase_re = re.compile(rf"\b{re.escape(norm_query)}\b") if len(norm_query) >= 2 else None

    scored: list[tuple[float, DocEntry]] = []
    for entry in entries:
        score = 0.0
        matched_keywords = 0

        if phrase_re is not None:
            if phrase_re.search(entry.norm_title):
                score += 18.0
            if phrase_re.search(entry.norm_path):
                score += 14.0
        leaf_name = strip_accents(Path(entry.rel_dir).name)
        if leaf_name == norm_query:
            score += 12.0

        for kw in keywords:
            idf = math.log((total_docs + 1) / (doc_freq[kw] + 1)) + 1.0
            title_s = _word_match_strength(kw, entry.title_words)
            path_s = _word_match_strength(kw, entry.path_words)
            body_s = _word_match_strength(kw, entry.body_words)

            if max(title_s, path_s, body_s) == 0.0:
                continue

            matched_keywords += 1
            score += (10.0 * title_s + 8.0 * path_s + 2.5 * body_s) * idf

        if matched_keywords == len(keywords) and score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda item: (-item[0], item[1].title))
    return [entry for _, entry in scored[:limit]]


def format_doc_results(entries: list[DocEntry], *, interactive_hint: bool = False) -> str:
    """Formate les résultats : titre, 3 premières lignes du 1er paragraphe, lien direct."""
    if not entries:
        return "Aucun document trouvé dans docs/."

    blocks: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        blocks.append(
            f"[{idx}] {entry.title}\n"
            f"{entry.excerpt}\n"
            f"Lire la suite : {entry.url}"
        )

    output = "\n\n".join(blocks)
    if interactive_hint:
        hint = (
            "Souhaitez-vous en lire plus ? Tapez « lire plus » (ou « lire 1 », « lire 2 »…) "
            "ou ouvrez le lien direct ci-dessus."
            if len(entries) > 1
            else "Souhaitez-vous en lire plus ? Tapez « lire plus » ou ouvrez le lien direct ci-dessus."
        )
        output = f"{output}\n\n{hint}"
    return output


def list_doc_categories(
    docs_dir: Path | str | None = None,
    base_url: str | None = None,
) -> str:
    """Liste les grandes rubriques du dossier docs/."""
    resolved_dir = resolve_docs_dir(docs_dir)
    if resolved_dir is None:
        return "Aucun dossier docs/ trouvé (définissez ALMA_DOCS_DIR ou --docs-dir)."

    resolved_url = resolve_docs_base_url(resolved_dir, base_url)
    entries = load_docs_index(resolved_dir, resolved_url)
    if not entries:
        return "Aucun document trouvé dans docs/."

    categories = sorted({Path(entry.rel_dir).parts[0] for entry in entries if entry.rel_dir != "."})
    lines = [
        f"Documentation disponible ({len(entries)} fiches dans {len(categories)} rubriques) : "
        f"{', '.join(categories)}."
    ]
    if resolved_url:
        lines.append(f"Index complet : {resolved_url}")
    lines.append("Utilisez « docs: <mots-clés> » (ex. « docs: knn », « docs: llm », « docs: neurone »).")
    return "\n".join(lines)
