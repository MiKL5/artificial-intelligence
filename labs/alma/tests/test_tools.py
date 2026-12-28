import os
from   pathlib       import Path
import tempfile
import unittest
from   unittest.mock import patch

from docs_store import (
    ENV_DOCS_DIR,
    ENV_DOCS_URL,
    load_docs_index,
    query_docs,
    resolve_docs_base_url,
    resolve_docs_dir,
)
from tools import (
    MAX_EXPRESSION_LENGTH,
    calculator,
    describe_capabilities,
    list_doc_categories,
    search_docs,
)


def _populate_sample_docs(root: Path) -> Path:
    """Crée un petit corpus Markdown temporaire pour des tests 100 % hermétiques."""
    files = {
        "README.md": "# Index racine\n\nTable des matières globale à ignorer.\n",
        "algo/knn/README.md": (
            "# **L'algorithme des KNN**<a href='..'><img src='x.png'></a>\n\n"
            "> Citation d'introduction\n\n"
            "## Table des matières\n"
            "1. [Vue d'ensemble](#vue)\n\n"
            "---\n"
            "## 1. Vue d'ensemble\n\n"
            "L'algorithme des K plus proches voisins (KNN) classe un point selon ses voisins.\n"
            "Il ne construit aucun modèle explicite lors de l'entraînement.\n"
            "La généralisation s'opère au moment de la prédiction.\n"
            "Quatrième ligne qui ne doit pas figurer dans l'extrait.\n"
        ),
        "generativeAi/llm/README.md": (
            "# **Qu’est-ce qu’un LLM ?**\n\n"
            "Un LLM (Large Language Model) est un grand modèle de langage entraîné sur du texte.\n"
        ),
        "generativeAi/mllm/README.md": (
            "# **Multimodal LLM (MLLM)**\n\n"
            "Un MLLM traite à la fois du texte, des images et de l'audio.\n"
        ),
        "bellmanEquation/readme.md": (
            "# **L’équation de Bellman**\n\n"
            "Relation récursive fondamentale en apprentissage par renforcement.\n"
        ),
        "neuralNetwork/Neuron/readme.md": (
            "# **Le neurone**\n\n"
            "Un neurone artificiel pondère ses entrées puis applique une fonction d'activation.\n"
        ),
        "algo/statégie/README.md": (
            "# **Stratégie et planification**\n\n"
            "Une stratégie choisit une action optimale dans un environnement stochastique.\n"
        ),
    }
    for rel_path, content in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    load_docs_index.cache_clear()
    return root


class TestCalculator(unittest.TestCase):
    def test_multiplication(self):
        self.assertEqual(calculator("12 * 18"), "216")

    def test_addition_subtraction_division(self):
        self.assertEqual(calculator("10 + 5 - 3"), "12")
        self.assertEqual(calculator("9 / 2"), "4.5")

    def test_floor_div_and_modulo(self):
        self.assertEqual(calculator("57 // 13"), "4")
        self.assertEqual(calculator("57 % 13"), "5")

    def test_euclidean_division_divmod(self):
        self.assertEqual(
            calculator("divmod(57, 13)"),
            "quotient = 4, reste = 5 (57 = 13 × 4 + 5)",
        )
        self.assertEqual(
            calculator("divmod(17, -5)"),
            "quotient = -3, reste = 2 (17 = -5 × -3 + 2)",
        )

    def test_euclidean_division_errors(self):
        self.assertIn("division par zéro", calculator("divmod(17, 0)"))
        self.assertIn("deux entiers", calculator("divmod(17.5, 5)"))
        self.assertTrue(calculator("divmod(17, 5) + 1").startswith("Erreur"))

    def test_bounded_power(self):
        self.assertEqual(calculator("2 ** 8"), "256")
        self.assertEqual(calculator("3 ** 2"), "9")
        self.assertIn("hors limites", calculator("2 ** 101"))
        self.assertIn("division par zéro", calculator("0 ** -1"))
        self.assertTrue(calculator("(-2) ** 0.5").startswith("Erreur"))

    def test_safe_math_functions(self):
        self.assertEqual(calculator("sqrt(81)"), "9.0")
        self.assertEqual(calculator("abs(-12)"), "12")
        self.assertEqual(calculator("round(3.14159, 2)"), "3.14")
        self.assertEqual(calculator("factorial(5)"), "120")

    def test_safe_math_function_errors(self):
        self.assertTrue(calculator("sqrt(-1)").startswith("Erreur"))
        self.assertTrue(calculator("factorial(-1)").startswith("Erreur"))
        self.assertIn("hors limites", calculator("factorial(101)"))
        self.assertTrue(calculator("factorial(2.5)").startswith("Erreur"))
        self.assertTrue(calculator("sqrt(x=4)").startswith("Erreur"))

    def test_parentheses(self):
        self.assertEqual(calculator("(2 + 3) * 4"), "20")

    def test_unary_operators(self):
        self.assertEqual(calculator("-5 + 2"), "-3")
        self.assertEqual(calculator("+5"), "5")

    def test_floats(self):
        self.assertEqual(calculator("1.5 + 2.5"), "4.0")

    def test_division_by_zero(self):
        self.assertTrue(calculator("1 / 0").startswith("Erreur"))
        self.assertTrue(calculator("1 // 0").startswith("Erreur"))
        self.assertTrue(calculator("1 % 0").startswith("Erreur"))

    def test_rejects_import(self):
        self.assertTrue(calculator("__import__('os')").startswith("Erreur"))

    def test_rejects_power(self):
        self.assertTrue(calculator("9**9**9").startswith("Erreur"))

    def test_rejects_text(self):
        self.assertTrue(calculator("abc").startswith("Erreur"))

    def test_rejects_booleans(self):
        self.assertTrue(calculator("True + 1").startswith("Erreur"))

    def test_rejects_empty_expression(self):
        self.assertTrue(calculator("   ").startswith("Erreur"))

    def test_rejects_too_long_expression(self):
        long_expr = "1+" * MAX_EXPRESSION_LENGTH + "1"
        self.assertIn("trop longue", calculator(long_expr))

    def test_rejects_non_finite_results(self):
        self.assertIn("hors limites", calculator("1e308 * 10"))
        self.assertIn("hors limites", calculator("1e308 * 10 - 1e308 * 10"))
        self.assertIn("hors limites", calculator("1e309"))

    def test_rejects_excessive_ast_depth(self):
        deep_expr = "-" * 150 + "1"
        self.assertTrue(calculator(deep_expr).startswith("Erreur"))


class TestSearchDocs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.docs_dir = _populate_sample_docs(Path(self._tmp.name) / "docs")
        self.base_url = "https://example.com/repo/tree/main/docs"

    def tearDown(self):
        self._tmp.cleanup()
        load_docs_index.cache_clear()

    def test_excerpt_first_paragraph_three_lines_and_direct_link(self):
        entries = query_docs("knn", docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry.title, "L'algorithme des KNN")
        self.assertEqual(len(entry.excerpt.splitlines()), 3)
        self.assertNotIn("Quatrième ligne", entry.excerpt)
        self.assertTrue(entry.excerpt.endswith("…"))
        self.assertEqual(entry.url, f"{self.base_url}/algo/knn")
        self.assertFalse(entry.url.endswith(".md"))

    def test_nfc_url_encoding_for_accented_directory(self):
        entries = query_docs("strategie", docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].url, f"{self.base_url}/algo/stat%C3%A9gie")

    def test_no_false_acronym_substring_match(self):
        entries = query_docs("llm", docs_dir=self.docs_dir, base_url=self.base_url)
        rel_dirs = [e.rel_dir for e in entries]
        self.assertEqual(rel_dirs[0], "generativeAi/llm")
        self.assertNotIn("bellmanEquation", rel_dirs)

    def test_docs_search_and_spelling_tolerance_hermetic(self):
        res_knn = search_docs("knn", docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertIn("L'algorithme des KNN", res_knn)
        self.assertIn(f"Lire la suite : {self.base_url}/algo/knn", res_knn)
        self.assertNotIn(".md", res_knn)

        res_llm = search_docs("llm", docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertTrue(res_llm.startswith("[1] Qu’est-ce qu’un LLM ?"))

        res_typo = search_docs("neuronne", docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertIn("Le neurone", res_typo)

    def test_decoupled_env_and_git_url_detection(self):
        # Sans .git ni URL explicite -> chemin relatif propre (aucune URL codée en dur)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_DOCS_URL, None)
            self.assertIsNone(resolve_docs_base_url(self.docs_dir))
            res_local = search_docs("knn", docs_dir=self.docs_dir, base_url="")
            self.assertIn("Lire la suite : docs/algo/knn", res_local)
            self.assertNotIn("github.com", res_local)

        # Variables d'environnement ALMA_DOCS_DIR et ALMA_DOCS_URL
        with patch.dict(
            os.environ,
            {ENV_DOCS_DIR: str(self.docs_dir), ENV_DOCS_URL: "https://docs.local/alma"},
        ):
            self.assertEqual(resolve_docs_dir(), self.docs_dir.resolve())
            self.assertEqual(resolve_docs_base_url(self.docs_dir), "https://docs.local/alma")
            self.assertIn("https://docs.local/alma/algo/knn", search_docs("knn"))

        # Détection automatique depuis .git/config (HTTPS et SSH) + .git/HEAD
        git_dir = self.docs_dir.parent / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text("ref: refs/heads/develop\n", encoding="utf-8")
        (git_dir / "config").write_text(
            '[remote "origin"]\n\turl = git@github.com:demo-org/demo-repo.git\n',
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_DOCS_URL, None)
            self.assertEqual(
                resolve_docs_base_url(self.docs_dir),
                "https://github.com/demo-org/demo-repo/tree/develop/docs",
            )

    def test_missing_docs_directory_handled_cleanly(self):
        missing = Path(self._tmp.name) / "inexistant"
        self.assertIn("Aucun dossier docs/ trouvé", search_docs("knn", docs_dir=missing))
        self.assertIn("Aucun dossier docs/ trouvé", list_doc_categories(docs_dir=missing))

    def test_list_categories_and_capabilities(self):
        categories = list_doc_categories(docs_dir=self.docs_dir, base_url=self.base_url)
        self.assertIn("Documentation disponible", categories)
        self.assertIn("algo", categories)
        self.assertIn(self.base_url, categories)
        caps = describe_capabilities()
        self.assertIn("docs:", caps)
        self.assertNotIn("note:", caps)

    def test_not_found_and_empty_query(self):
        self.assertEqual(
            search_docs("zzz", docs_dir=self.docs_dir, base_url=self.base_url),
            "Aucun document trouvé dans docs/.",
        )
        self.assertEqual(
            search_docs("   ", docs_dir=self.docs_dir, base_url=self.base_url),
            "Aucun document trouvé dans docs/.",
        )


if __name__ == "__main__":
    unittest.main()
