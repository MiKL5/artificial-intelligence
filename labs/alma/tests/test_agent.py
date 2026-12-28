from   contextlib    import redirect_stdout
import io
import json
import os
from   pathlib       import Path
import tempfile
import time
import unittest
from   unittest.mock import patch

from agent      import run_agent
from docs_store import ENV_DOCS_DIR, ENV_DOCS_URL, load_docs_index
from llm        import FakeLLM
from main       import main, run_interactive
from tools      import build_tools


def _populate_sample_docs(root: Path) -> Path:
    """Crée un corpus Markdown temporaire pour rendre tous les tests hermétiques."""
    files = {
        "algo/knn/README.md": (
            "# **L'algorithme des KNN**\n\n"
            "L'algorithme des K plus proches voisins (KNN) classe un point selon ses voisins.\n"
            "Il mémorise le jeu de données d'entraînement.\n"
            "La prédiction s'effectue par vote majoritaire.\n"
            "Ligne supplémentaire pour le mode lire plus.\n"
        ),
        "generativeAi/llm/README.md": (
            "# **Qu’est-ce qu’un LLM ?**\n\n"
            "LLM signifie Large Language Model, un grand modèle de langage.\n"
        ),
        "generativeAi/mllm/README.md": (
            "# **Modèle Multimodal (MLLM)**\n\n"
            "Un MLLM est un LLM capable de traiter texte, image et audio.\n"
        ),
        "basics/agi/readme.md": (
            "# **Intelligence générale artificielle (AGI)**\n\n"
            "L'AGI désigne une IA généraliste capable de résoudre des tâches variées.\n"
        ),
        "neuralNetwork/Neuron/readme.md": (
            "# **Le neurone**\n\n"
            "Le neurone artificiel calcule une somme pondérée suivie d'une activation.\n"
        ),
    }
    for rel_path, content in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    load_docs_index.cache_clear()
    return root


class AlwaysCallsTool:
    def complete(self, messages):
        return json.dumps({"action": "tool", "name": "calculator", "input": "1+1"})


class CallsUnknownTool:
    def complete(self, messages):
        return json.dumps({"action": "tool", "name": "rm_rf", "input": ""})


class CallsUnhashableTool:
    def complete(self, messages):
        return json.dumps({"action": "tool", "name": ["calculator"], "input": "1+1"})


class ReturnsGarbage:
    def complete(self, messages):
        return "ceci n'est pas du JSON"


class ReturnsNonDictJSON:
    def complete(self, messages):
        return "[1, 2, 3]"


class ReturnsNone:
    def complete(self, messages):
        return None


class ReturnsUnknownAction:
    def complete(self, messages):
        return json.dumps({"action": "dance"})


class ReturnsNullAnswer:
    def complete(self, messages):
        return json.dumps({"action": "final", "answer": None})


class TwoStepLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        if self.calls == 1:
            return json.dumps({"action": "tool", "name": "calculator", "input": "2 + 3"})
        if self.calls == 2:
            previous = messages[-1]["content"]
            return json.dumps(
                {"action": "tool", "name": "calculator", "input": f"{previous} * 4"}
            )
        return json.dumps({"action": "final", "answer": messages[-1]["content"]})


class MutatesMessagesLLM:
    """Vérifie que run_agent protège son historique par copie défensive."""

    def __init__(self):
        self.seen_lengths: list[int] = []

    def complete(self, messages):
        self.seen_lengths.append(len(messages))
        messages.clear()
        if len(self.seen_lengths) == 1:
            return json.dumps({"action": "tool", "name": "calculator", "input": "2 + 3"})
        return json.dumps({"action": "final", "answer": "ok"})


class ReturnsNullToolInput:
    def __init__(self):
        self.called = False

    def complete(self, messages):
        if not self.called:
            self.called = True
            return json.dumps({"action": "tool", "name": "echo", "input": None})
        return json.dumps({"action": "final", "answer": messages[-1]["content"]})


class _HermeticDocsTestCase(unittest.TestCase):
    """Isole chaque test sur un dossier docs/ temporaire et une URL fictive."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.docs_dir = _populate_sample_docs(Path(self._tmp.name) / "docs")
        self.base_url = "https://example.com/repo/tree/main/docs"
        self._env_patch = patch.dict(
            os.environ,
            {ENV_DOCS_DIR: str(self.docs_dir), ENV_DOCS_URL: self.base_url},
        )
        self._env_patch.start()
        self.llm = FakeLLM(docs_dir=self.docs_dir, base_url=self.base_url)
        self.tools = build_tools(docs_dir=self.docs_dir, base_url=self.base_url)

    def tearDown(self):
        self._env_patch.stop()
        self._tmp.cleanup()
        load_docs_index.cache_clear()


class TestAgent(_HermeticDocsTestCase):
    def test_arithmetic_end_to_end(self):
        answer = run_agent("Combien font 12 * 18 ?", self.llm, tools=self.tools)
        self.assertIn("216", answer)

    def test_french_words_and_mixed_arithmetic(self):
        self.assertEqual(run_agent("2 plus 3", self.llm, tools=self.tools), "Le résultat est 5")
        self.assertEqual(run_agent("57 fois treize", self.llm, tools=self.tools), "Le résultat est 741")
        self.assertEqual(run_agent("cinquante-sept fois treize", self.llm, tools=self.tools), "Le résultat est 741")
        self.assertEqual(
            run_agent("quatre-vingt-dix-neuf moins dix-sept", self.llm, tools=self.tools),
            "Le résultat est 82",
        )
        self.assertEqual(
            run_agent("trois virgule zéro cinq fois cent", self.llm, tools=self.tools),
            "Le résultat est 305.0",
        )

    def test_french_math_with_common_spelling_mistakes(self):
        self.assertEqual(run_agent("cinquante sept foix traize", self.llm, tools=self.tools), "Le résultat est 741")
        self.assertEqual(
            run_agent("divison euclidiene de cent par sept", self.llm, tools=self.tools),
            "Le résultat est quotient = 14, reste = 2 (100 = 7 × 14 + 2)",
        )
        self.assertEqual(run_agent("2 puisance 8", self.llm, tools=self.tools), "Le résultat est 256")
        self.assertEqual(run_agent("3 au care", self.llm, tools=self.tools), "Le résultat est 9")
        self.assertEqual(run_agent("rassine care de 81", self.llm, tools=self.tools), "Le résultat est 9.0")

    def test_euclidean_division_and_advanced_operations(self):
        self.assertEqual(
            run_agent("division euclidienne de 57 par treize", self.llm, tools=self.tools),
            "Le résultat est quotient = 4, reste = 5 (57 = 13 × 4 + 5)",
        )
        self.assertEqual(
            run_agent("57 divisé euclidiennement par 13", self.llm, tools=self.tools),
            "Le résultat est quotient = 4, reste = 5 (57 = 13 × 4 + 5)",
        )
        self.assertEqual(run_agent("quotient de 57 par treize", self.llm, tools=self.tools), "Le résultat est 4")
        self.assertEqual(run_agent("reste de 57 par treize", self.llm, tools=self.tools), "Le résultat est 5")
        self.assertEqual(run_agent("57 modulo 13", self.llm, tools=self.tools), "Le résultat est 5")
        self.assertEqual(run_agent("2^8", self.llm, tools=self.tools), "Le résultat est 256")
        self.assertEqual(run_agent("deux au cube", self.llm, tools=self.tools), "Le résultat est 8")
        self.assertEqual(run_agent("racine carrée de 81 plus 1", self.llm, tools=self.tools), "Le résultat est 10.0")
        self.assertEqual(run_agent("valeur absolue de moins douze", self.llm, tools=self.tools), "Le résultat est 12")
        self.assertEqual(run_agent("factorielle de cinq", self.llm, tools=self.tools), "Le résultat est 120")
        self.assertEqual(run_agent("5!", self.llm, tools=self.tools), "Le résultat est 120")
        self.assertEqual(run_agent("somme de douze et trente-huit", self.llm, tools=self.tools), "Le résultat est 50")
        self.assertEqual(
            run_agent("différence entre cinquante et treize", self.llm, tools=self.tools),
            "Le résultat est 37",
        )
        self.assertEqual(run_agent("produit de sept et huit", self.llm, tools=self.tools), "Le résultat est 56")

    def test_et_and_ampersand_addition_without_joke(self):
        self.assertEqual(run_agent("2 et 2", self.llm, tools=self.tools), "Le résultat est 4")
        self.assertEqual(run_agent("1et1", self.llm, tools=self.tools), "Le résultat est 2")
        self.assertEqual(run_agent("4&4", self.llm, tools=self.tools), "Le résultat est 8")
        self.assertEqual(run_agent("3 et 3 font 6", self.llm, tools=self.tools), "Le résultat est 6")
        self.assertEqual(run_agent("1 et 2 et 3", self.llm, tools=self.tools), "Le résultat est 6")
        self.assertEqual(run_agent("vingt et un et deux", self.llm, tools=self.tools), "Le résultat est 23")
        self.assertEqual(run_agent("(2 et 2) * 3", self.llm, tools=self.tools), "Le résultat est 12")

    def test_multiplier_equivalences(self):
        for expr in (
            "57 * 13",
            "57 fois 13",
            "57 multiplier 13",
            "57 multiplier par 13",
            "57 multiplié 13",
            "57 multiplié par treize",
            "multiplier 57 par treize",
            "multiplier 57 et 13",
        ):
            self.assertEqual(run_agent(expr, self.llm, tools=self.tools), "Le résultat est 741", msg=expr)

    def test_unicode_symbols_and_regional_french_numbers(self):
        self.assertEqual(run_agent("12 × 3", self.llm, tools=self.tools), "Le résultat est 36")
        self.assertEqual(run_agent("15 ÷ 3", self.llm, tools=self.tools), "Le résultat est 5.0")
        self.assertEqual(run_agent("10 − 4", self.llm, tools=self.tools), "Le résultat est 6")
        self.assertEqual(run_agent("5²", self.llm, tools=self.tools), "Le résultat est 25")
        self.assertEqual(run_agent("2³", self.llm, tools=self.tools), "Le résultat est 8")
        self.assertEqual(run_agent("√81", self.llm, tools=self.tools), "Le résultat est 9.0")
        self.assertEqual(run_agent("√(9 + 16)", self.llm, tools=self.tools), "Le résultat est 5.0")
        self.assertEqual(run_agent("3,5 + 2,5", self.llm, tools=self.tools), "Le résultat est 6.0")
        self.assertEqual(run_agent("septante plus nonante", self.llm, tools=self.tools), "Le résultat est 160")
        self.assertEqual(run_agent("huitante moins octante", self.llm, tools=self.tools), "Le résultat est 0")
        self.assertEqual(
            run_agent("deux mille vingt-six moins mille", self.llm, tools=self.tools),
            "Le résultat est 1026",
        )
        self.assertEqual(
            run_agent("un million divisé par mille", self.llm, tools=self.tools),
            "Le résultat est 1000.0",
        )

    def test_negative_arithmetic_end_to_end(self):
        self.assertEqual(run_agent("Combien font -5 + 2 ?", self.llm, tools=self.tools), "Le résultat est -3")

    def test_parenthesized_context_arithmetic(self):
        self.assertEqual(run_agent("Calcule (ex: (2 + 3) * 4)", self.llm, tools=self.tools), "Le résultat est 20")

    def test_division_by_zero_end_to_end(self):
        self.assertEqual(run_agent("Combien font 1 / 0 ?", self.llm, tools=self.tools), "Erreur : division par zéro.")

    def test_docs_end_to_end(self):
        answer = run_agent("docs: knn", self.llm, tools=self.tools)
        self.assertIn("KNN", answer)
        self.assertIn(f"Lire la suite : {self.base_url}/algo/knn", answer)
        self.assertNotIn(".md", answer)

        self.assertIn("Le neurone", run_agent("dosc: neuronne", self.llm, tools=self.tools))
        self.assertIn("Qu’est-ce qu’un LLM ?", run_agent("docs llm", self.llm, tools=self.tools))
        self.assertIn("KNN", run_agent("cherche dans les docs knn", self.llm, tools=self.tools))
        self.assertIn("AGI", run_agent("documentation: agi", self.llm, tools=self.tools))
        self.assertIn("Documentation disponible", run_agent("docs", self.llm, tools=self.tools))
        self.assertEqual(run_agent("docs: ", self.llm, tools=self.tools), "Aucun document trouvé dans docs/.")
        self.assertEqual(run_agent("docs: zzz", self.llm, tools=self.tools), "Aucun document trouvé dans docs/.")

    def test_legacy_note_command_is_removed(self):
        answer = run_agent("note: git", self.llm, tools=self.tools)
        self.assertIn("Je ne sais pas", answer)
        self.assertIn("docs:", answer)

    def test_unknown_request_reminds_capabilities(self):
        answer = run_agent("Bonjour", self.llm, tools=self.tools)
        self.assertIn("Je ne sais pas", answer)
        self.assertIn("Voici ce que je sais faire", answer)
        self.assertIn("division euclidienne", answer)
        self.assertIn("docs: knn", answer)

    def test_everyday_french_sentences_not_misread_as_math(self):
        for sentence in (
            "Il fait -5 degrés",
            "J'ai trois chats",
            "3 mois",
            "il fait nuit",
            "et puis 3",
            "vingt et un",
            "Un chien et un chat",
        ):
            answer = run_agent(sentence, self.llm, tools=self.tools)
            self.assertIn("Je ne sais pas", answer, msg=sentence)
            self.assertIn("Voici ce que je sais faire", answer, msg=sentence)

    def test_trace_callback_records_tool_loop_steps(self):
        traces: list[str] = []
        answer = run_agent("57 fois treize", self.llm, tools=self.tools, trace=traces.append)
        self.assertEqual(answer, "Le résultat est 741")
        self.assertEqual(len(traces), 3)
        self.assertIn("[Step 1] LLM -> tool: calculator('57 * 13')", traces[0])
        self.assertIn("[Step 1] Tool calculator -> '741'", traces[1])
        self.assertIn("[Step 2] LLM -> final", traces[2])

    def test_trace_callback_records_error_paths(self):
        cases = [
            (ReturnsNone(), "non textuelle"),
            (ReturnsGarbage(), "JSON invalide"),
            (ReturnsNonDictJSON(), "JSON non-objet"),
            (CallsUnknownTool(), "outil inconnu"),
            (ReturnsUnknownAction(), "action inconnue"),
        ]
        for llm, expected_trace in cases:
            traces: list[str] = []
            run_agent("peu importe", llm, trace=traces.append)
            self.assertTrue(any(expected_trace in t for t in traces), msg=expected_trace)

        traces_exc: list[str] = []
        run_agent(
            "1 + 1",
            self.llm,
            tools={"calculator": lambda _: (_ for _ in ()).throw(RuntimeError("boom"))},
            trace=traces_exc.append,
        )
        self.assertTrue(any("exception" in t for t in traces_exc))

    def test_messages_defensive_copy_prevents_llm_mutation(self):
        llm = MutatesMessagesLLM()
        self.assertEqual(run_agent("test", llm), "ok")
        self.assertEqual(llm.seen_lengths, [1, 3])

    def test_null_tool_input_is_normalized_to_empty_string(self):
        received: list[str] = []

        def echo(text: str) -> str:
            received.append(text)
            return f"echo:{text!r}"

        answer = run_agent("test", ReturnsNullToolInput(), tools={"echo": echo})
        self.assertEqual(received, [""])
        self.assertEqual(answer, "echo:''")

    def test_step_limit(self):
        traces: list[str] = []
        answer = run_agent("peu importe", AlwaysCallsTool(), trace=traces.append)
        self.assertIn("nombre maximal de pas", answer)
        self.assertIn("Arrêt", traces[-1])

    def test_invalid_max_steps_raises(self):
        with self.assertRaises(ValueError):
            run_agent("peu importe", self.llm, max_steps=0)

    def test_unknown_tool_refused(self):
        self.assertIn("outil inconnu", run_agent("peu importe", CallsUnknownTool()))

    def test_unhashable_tool_name_refused(self):
        self.assertIn("outil inconnu", run_agent("peu importe", CallsUnhashableTool()))

    def test_unreadable_response(self):
        self.assertIn("illisible", run_agent("peu importe", ReturnsGarbage()))

    def test_non_dict_json_response(self):
        self.assertIn("illisible", run_agent("peu importe", ReturnsNonDictJSON()))

    def test_non_string_response(self):
        self.assertIn("illisible", run_agent("peu importe", ReturnsNone()))

    def test_unknown_action(self):
        self.assertIn("action inconnue", run_agent("peu importe", ReturnsUnknownAction()))

    def test_null_answer_returns_empty_string(self):
        self.assertEqual(run_agent("peu importe", ReturnsNullAnswer()), "")

    def test_multi_step_tool_chaining(self):
        self.assertEqual(run_agent("peu importe", TwoStepLLM()), "20")

    def test_tool_exception_is_handled(self):
        def broken_tool(_: str) -> str:
            raise RuntimeError("boom")

        answer = run_agent("1 + 1", self.llm, tools={"calculator": broken_tool})
        self.assertIn("échec de l'outil", answer)

    def test_fake_llm_empty_messages(self):
        decision = json.loads(self.llm.complete([]))
        self.assertEqual(decision["action"], "final")
        self.assertIn("Voici ce que je sais faire", decision["answer"])

    def test_fake_llm_no_redos_backtracking(self):
        payload = "(" * 1000 + "+" * 1000 + "a"
        start = time.perf_counter()
        answer = run_agent(payload, self.llm, tools=self.tools)
        elapsed = time.perf_counter() - start
        self.assertIn("Je ne sais pas", answer)
        self.assertLess(elapsed, 0.2)


class TestMainCLI(_HermeticDocsTestCase):
    def test_demo_flag(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--demo"])
        self.assertIn("216", buf.getvalue())

    def test_trace_flag_cli(self):
        outputs: list[str] = []
        main(["--trace", "57", "fois", "treize"], output_fn=outputs.append)
        joined = "\n".join(outputs)
        self.assertIn("[Step 1] LLM -> tool: calculator('57 * 13')", joined)
        self.assertIn("Le résultat est 741", joined)

    def test_direct_docs_arg_and_cli_override_flags(self):
        outputs: list[str] = []
        main(
            ["--docs-dir", str(self.docs_dir), "--docs-url=https://custom.docs/kb", "docs:", "knn"],
            output_fn=outputs.append,
        )
        self.assertEqual(len(outputs), 1)
        self.assertIn("KNN", outputs[0])
        self.assertIn("Lire la suite : https://custom.docs/kb/algo/knn", outputs[0])

    def test_missing_option_value_reports_clean_error(self):
        outputs: list[str] = []
        main(["--docs-dir"], output_fn=outputs.append)
        self.assertIn("attend une valeur", outputs[0])

    def test_negative_number_cli_args(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["-5", "+", "2"])
        self.assertIn("-3", buf.getvalue())

    def test_help_flag(self):
        for flag in ("--help", "-h"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                main([flag])
            output = buf.getvalue()
            self.assertIn("ALMA", output, msg=flag)
            self.assertIn("Utiliser :", output, msg=flag)
            self.assertIn("--trace", output, msg=flag)
            self.assertIn("--docs-dir", output, msg=flag)

    def test_trace_aliases_and_demo_combined(self):
        for flag in ("-v", "--verbose", "--trace"):
            outputs: list[str] = []
            main([flag, "--demo"], output_fn=outputs.append)
            joined = "\n".join(outputs)
            self.assertIn("[Step 1] LLM -> tool: calculator('12 * 18')", joined, msg=flag)
            self.assertIn("Le résultat est 216", joined, msg=flag)

    def test_no_args_starts_interactive_mode_and_announces_capabilities(self):
        replies = iter(["57 fois treize", "quitter"])
        prompts: list[str] = []
        outputs: list[str] = []

        def fake_input(prompt: str) -> str:
            prompts.append(prompt)
            return next(replies)

        main([], input_fn=fake_input, output_fn=outputs.append)
        transcript = "\n".join(outputs)
        self.assertTrue(all(p == "Vous ➜ " for p in prompts))
        self.assertIn("Hello ! Je suis Alma", transcript)
        self.assertIn("Voici ce que je sais faire", transcript)
        self.assertIn("Alma ➜ Que puis-je faire ?", transcript)
        self.assertIn("Alma ➜ Le résultat est 741", transcript)
        self.assertIn("Alma ➜ Au revoir !", transcript)

    def test_whitespace_args_and_interactive_flag_with_trace(self):
        replies = iter(["2 + 2", "quitter"])
        outputs: list[str] = []
        main(["-i", "--trace"], input_fn=lambda _: next(replies), output_fn=outputs.append)
        transcript = "\n".join(outputs)
        self.assertIn("[Step 1] LLM -> tool: calculator('2 + 2')", transcript)
        self.assertIn("Alma ➜ Le résultat est 4", transcript)

        replies_ws = iter(["quitter"])
        outputs_ws: list[str] = []
        main(["   "], input_fn=lambda _: next(replies_ws), output_fn=outputs_ws.append)
        self.assertIn("Alma ➜ Que puis-je faire ?", "\n".join(outputs_ws))

    def test_interactive_multi_word_and_friendly_exit_commands(self):
        for exit_cmd in ("à bientôt", "à bientôt !", "au revoir", "salut", "bye", "chao", "ciao"):
            replies = iter([exit_cmd])
            outputs: list[str] = []
            run_interactive(input_fn=lambda _: next(replies), output_fn=outputs.append)
            self.assertIn("Alma ➜ Au revoir !", "\n".join(outputs), msg=exit_cmd)

    def test_interactive_docs_and_read_more(self):
        replies = iter(["docs: llm", "lire 2", "lire 99", "quitter"])
        outputs: list[str] = []
        run_interactive(
            docs_dir=self.docs_dir,
            base_url=self.base_url,
            input_fn=lambda _: next(replies),
            output_fn=outputs.append,
        )
        transcript = "\n".join(outputs)
        self.assertIn("Souhaitez-vous en lire plus ? Tapez « lire plus » (ou « lire 1 », « lire 2 »…)", transcript)
        self.assertIn(f"Lien direct : {self.base_url}/", transcript)
        self.assertIn("Choisissez un numéro entre 1 et", transcript)

    def test_interactive_read_more_without_prior_docs_does_not_crash(self):
        replies = iter(["lire plus", "quitter"])
        outputs: list[str] = []
        run_interactive(input_fn=lambda _: next(replies), output_fn=outputs.append)
        transcript = "\n".join(outputs)
        self.assertIn("Je ne sais pas traiter cette demande.", transcript)
        self.assertIn("Alma ➜ Au revoir !", transcript)

    def test_interactive_toggle_trace_on_off_and_typo_exit(self):
        replies = iter(["trace", "2 et 2", "trace", "3 et 3", "quiter"])
        outputs: list[str] = []
        run_interactive(input_fn=lambda _: next(replies), output_fn=outputs.append)
        transcript = "\n".join(outputs)
        self.assertIn("Alma ➜ Mode trace activé.", transcript)
        self.assertIn("[Step 1] LLM -> tool: calculator('2 + 2')", transcript)
        self.assertIn("Alma ➜ Mode trace désactivé.", transcript)
        self.assertNotIn("calculator('3 + 3')", transcript)
        self.assertIn("Alma ➜ Le résultat est 6", transcript)
        self.assertIn("Alma ➜ Au revoir !", transcript)

    def test_interactive_help_and_empty_input(self):
        replies = iter(["   ", "aide", "quitter"])
        outputs: list[str] = []
        run_interactive(input_fn=lambda _: next(replies), output_fn=outputs.append)
        transcript = "\n".join(outputs)
        self.assertIn("Quelle est votre demande ?", transcript)
        self.assertIn("docs: knn", transcript)
        self.assertIn("Alma ➜ Au revoir !", transcript)

    def test_interactive_handles_eof(self):
        def raise_eof(_: str) -> str:
            raise EOFError

        outputs: list[str] = []
        run_interactive(input_fn=raise_eof, output_fn=outputs.append)
        self.assertIn("Au revoir", "\n".join(outputs))

    def test_interactive_handles_keyboard_interrupt(self):
        def raise_interrupt(_: str) -> str:
            raise KeyboardInterrupt

        outputs: list[str] = []
        run_interactive(input_fn=raise_interrupt, output_fn=outputs.append)
        self.assertIn("Au revoir", "\n".join(outputs))


if __name__ == "__main__":
    unittest.main()
