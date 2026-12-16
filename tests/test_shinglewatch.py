import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shinglewatch as sw  # noqa: E402


def seq(prefix, start, count):
    return " ".join(f"{prefix}{index}" for index in range(start, start + count))


def doc(doc_id, text, source="test.jsonl"):
    return sw.make_doc(doc_id, source, text)


def write_jsonl(path, records):
    Path(path).write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def run_cli(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = sw.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TokenizationAndShinglesTests(unittest.TestCase):
    def test_tokenize_lowercases_and_splits_on_punctuation_and_underscores(self):
        self.assertEqual(
            sw.tokenize("Hello, WORLD! chain_of-thought 42 naïve"),
            ["hello", "world", "chain", "of", "thought", "42", "naïve"],
        )

    def test_build_shingles_counts_unique_grams_and_deterministically_hashes(self):
        tokens = sw.tokenize("a b c d e f")
        shingles = sw.build_shingles(tokens, 4)
        self.assertEqual(len(shingles), 3)
        self.assertEqual(shingles, sw.build_shingles(tokens, 4))
        self.assertNotEqual(sw.hash_shingle(("a", "b")), sw.hash_shingle(("b", "a")))
        self.assertIsInstance(sw.hash_shingle(("a", "b")), int)

        repeated = sw.tokenize("a a a a a a")
        self.assertEqual(len(sw.build_shingles(repeated, 3)), 1)
        self.assertEqual(sw.build_shingles(tokens, 9), frozenset())
        with self.assertRaises(sw.ConfigError):
            sw.build_shingles(tokens, 0)

    def test_jaccard_and_minhash_estimate_track_exact_similarity(self):
        left = sw.build_shingles(sw.tokenize(seq("a", 0, 40)), 8)
        right = sw.build_shingles(sw.tokenize(seq("a", 20, 40)), 8)
        exact = sw.jaccard(left, right)
        self.assertAlmostEqual(exact, 13 / 53, places=6)

        sig_left = sw.minhash_signature(left, 256)
        sig_right = sw.minhash_signature(right, 256)
        estimate = sw.minhash_estimate(sig_left, sig_right)
        self.assertLess(abs(estimate - exact), 0.12)
        self.assertEqual(sw.minhash_estimate(sig_left, sig_left), 1.0)
        self.assertAlmostEqual(sw.minhash_estimate(sig_left, sw.minhash_signature(right, 256)), estimate)
        self.assertEqual(sw.jaccard(frozenset(), frozenset()), 0.0)
        self.assertEqual(sw.jaccard(left, frozenset()), 0.0)

        with self.assertRaises(ValueError):
            sw.minhash_signature([], 8)
        with self.assertRaises(ValueError):
            sw.minhash_estimate((1, 2), (1,))

    def test_validate_params_rejects_bad_values(self):
        sw.validate_params(8, 128, 32, 0.5, 0.5)
        bad_cases = [
            (0, 128, 32, 0.5, 0.5),
            (8, 0, 32, 0.5, 0.5),
            (8, 128, 0, 0.5, 0.5),
            (8, 10, 3, 0.5, 0.5),
            (8, 128, 32, 1.5, 0.5),
            (8, 128, 32, 0.5, -0.1),
        ]
        for values in bad_cases:
            with self.assertRaises(sw.ConfigError):
                sw.validate_params(*values)


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            doc("c1", seq("w", 0, 60), "c.jsonl"),
            doc("c2", seq("y", 0, 50), "c.jsonl"),
        ]

    def test_verbatim_subdoc_partial_and_clean_statuses(self):
        evals = [
            doc("e_verbatim", seq("w", 0, 60)),
            doc("e_subdoc", seq("w", 0, 20)),
            doc("e_partial", seq("w", 0, 32) + " " + seq("z", 0, 15)),
            doc("e_clean", seq("q", 0, 40)),
        ]
        result = sw.analyze(evals, self.corpus)
        by_id = {match["eval_id"]: match for match in result["matches"]}

        verbatim = by_id["e_verbatim"]
        self.assertEqual(verbatim["status"], "verbatim")
        self.assertTrue(verbatim["flagged"])
        self.assertEqual(verbatim["containment"], 1.0)
        self.assertEqual(verbatim["jaccard"], 1.0)
        self.assertEqual(verbatim["corpus_id"], "c1")
        self.assertEqual(verbatim["matched_ngram"], seq("w", 0, 8))

        # Every eval shingle appears in c1, even though c1 is much longer: containment wins.
        subdoc = by_id["e_subdoc"]
        self.assertEqual(subdoc["status"], "verbatim")
        self.assertEqual(subdoc["containment"], 1.0)
        self.assertLess(subdoc["jaccard"], 0.3)

        partial = by_id["e_partial"]
        self.assertEqual(partial["status"], "partial")
        self.assertTrue(partial["flagged"])
        self.assertEqual(partial["containment"], 0.625)
        self.assertEqual(partial["jaccard"], 0.3676)
        self.assertEqual(partial["corpus_id"], "c1")
        self.assertTrue(partial["matched_ngram"])

        clean = by_id["e_clean"]
        self.assertEqual(clean["status"], "clean")
        self.assertFalse(clean["flagged"])
        self.assertEqual(clean["containment"], 0.0)
        self.assertEqual(clean["jaccard"], 0.0)
        self.assertIsNone(clean["corpus_id"])
        self.assertIsNone(clean["matched_ngram"])

        self.assertEqual(
            result["summary"],
            {
                "evaluated": 4,
                "flagged": 3,
                "verbatim": 2,
                "near": 0,
                "partial": 1,
                "clean": 1,
                "flagged_share": 0.75,
            },
        )

    def test_lsh_plus_exact_verification_finds_near_duplicate(self):
        corpus = [doc("c1", seq("n", 0, 80), "c.jsonl")]
        eval_text = seq("n", 0, 40) + " " + seq("m", 0, 5) + " " + seq("n", 45, 35)
        result = sw.analyze([doc("e_near", eval_text)], corpus)
        match = result["matches"][0]

        self.assertEqual(match["status"], "near")
        self.assertTrue(match["flagged"])
        self.assertEqual(match["corpus_id"], "c1")
        self.assertAlmostEqual(match["containment"], 0.8356, places=4)
        self.assertAlmostEqual(match["jaccard"], 0.7176, places=4)
        self.assertNotEqual(match["matched_ngram"], seq("m", 0, 8))
        evidence_tokens = match["matched_ngram"].split()
        self.assertEqual(len(evidence_tokens), 8)
        self.assertTrue(set(evidence_tokens).issubset({f"n{i}" for i in range(80)}))
        self.assertEqual(result["params"]["rows"], 4)

    def test_thresholds_change_status_classification(self):
        corpus = [doc("c1", seq("n", 0, 80), "c.jsonl")]
        eval_text = seq("n", 0, 40) + " " + seq("m", 0, 5) + " " + seq("n", 45, 35)

        strict = sw.analyze([doc("e_near", eval_text)], corpus, threshold=0.9)
        self.assertEqual(strict["matches"][0]["status"], "partial")

        lenient_flag = sw.analyze(
            [doc("e_partial", seq("w", 0, 32) + " " + seq("z", 0, 15))],
            self.corpus,
            flag_containment=0.9,
        )
        self.assertEqual(lenient_flag["matches"][0]["status"], "clean")
        self.assertEqual(lenient_flag["summary"]["flagged"], 0)

        zero_flag = sw.analyze(
            [doc("e_partial", seq("w", 0, 32) + " " + seq("z", 0, 15))],
            self.corpus,
            flag_containment=0.0,
        )
        self.assertEqual(zero_flag["matches"][0]["status"], "partial")

    def test_split_across_corpus_docs_is_clean_but_reports_global_containment(self):
        corpus = [doc("c1", seq("w", 0, 60), "c.jsonl"), doc("c2", seq("y", 0, 60), "c.jsonl")]
        eval_doc = doc("e_split", seq("w", 0, 32) + " " + seq("y", 0, 32))
        match = sw.analyze([eval_doc], corpus)["matches"][0]

        self.assertEqual(match["status"], "clean")
        self.assertFalse(match["flagged"])
        self.assertAlmostEqual(match["global_containment"], 0.8772, places=4)
        self.assertEqual(match["corpus_id"], "c1")

    def test_short_documents_are_skipped_and_reported(self):
        corpus = [doc("c1", seq("w", 0, 30)), doc("c_short", "too short")]
        evals = [doc("e1", seq("w", 0, 30)), doc("e_short", "tiny")]
        result = sw.analyze(evals, corpus)

        self.assertEqual(result["skipped_short_eval"], 1)
        self.assertEqual(result["skipped_short_corpus"], 1)
        self.assertEqual([match["eval_id"] for match in result["matches"]], ["e1"])
        self.assertEqual(result["matches"][0]["status"], "verbatim")

        with self.assertRaises(sw.DataError):
            sw.analyze([doc("e_short", "tiny")], corpus)
        with self.assertRaises(sw.DataError):
            sw.analyze([evals[0]], [corpus[1]])
        with self.assertRaises(sw.DataError):
            sw.analyze([], corpus)
        with self.assertRaises(sw.DataError):
            sw.analyze(evals, [])

    def test_unicode_and_case_are_normalized(self):
        corpus = [doc("c1", "Über die Brücke gehen wir heute gemeinsam nach Hause und bleiben dort")]
        evals = [doc("e1", "ÜBER DIE BRÜCKE GEHEN WIR HEUTE GEMEINSAM NACH HAUSE UND BLEIBEN DORT")]
        match = sw.analyze(evals, corpus)["matches"][0]

        self.assertEqual(match["status"], "verbatim")
        self.assertEqual(match["containment"], 1.0)

    def test_matches_brute_force_reference_on_fixed_random_corpus(self):
        rng = random.Random(20261216)
        vocab = [f"v{i}" for i in range(120)]

        def random_text(length):
            return " ".join(rng.choice(vocab) for _ in range(length))

        corpus_texts = [random_text(rng.randint(30, 55)) for _ in range(24)]
        corpus = [doc(f"c{i}", text) for i, text in enumerate(corpus_texts)]
        vectors = []
        evals = []

        for i in range(4):
            words = corpus_texts[i].split()
            evals.append(doc(f"copy-{i}", " ".join(words)))

        for i in range(4, 8):
            words = corpus_texts[i].split()
            words[rng.randrange(len(words))] = f"mutated{i}"
            evals.append(doc(f"mut-{i}", " ".join(words)))

        for i in range(8, 10):
            words = corpus_texts[i].split()
            evals.append(doc(f"sub-{i}", " ".join(words[:20])))

        for i in range(10, 16):
            evals.append(doc(f"rand-{i}", random_text(45)))

        for i in range(16, 18):
            left, right = rng.sample(range(24), 2)
            a, b = corpus_texts[left].split(), corpus_texts[right].split()
            evals.append(doc(f"stitch-{i}", " ".join(a[: len(a) // 2] + b[: len(b) // 2])))

        for d in corpus:
            vectors.append(sw.build_shingles(d.tokens, 8))

        result = sw.analyze(evals, corpus)

        for match, eval_doc in zip(result["matches"], evals):
            eval_shingles = sw.build_shingles(eval_doc.tokens, 8)
            overlaps = []
            for index, corpus_shingles in enumerate(vectors):
                inter = len(eval_shingles & corpus_shingles)
                overlaps.append(
                    (
                        inter,
                        inter / len(eval_shingles),
                        inter / (len(eval_shingles) + len(corpus_shingles) - inter),
                        index,
                    )
                )
            best_exact = max(overlaps, key=lambda item: (item[0], -item[3]))
            near_pairs = [item for item in overlaps if item[0] > 0 and item[2] >= 0.5]

            if best_exact[1] == 1.0:
                expected_status, expected_index = "verbatim", best_exact[3]
            elif near_pairs:
                best_near = max(near_pairs, key=lambda item: (item[2], item[1], -item[3]))
                expected_status, expected_index = "near", best_near[3]
            elif best_exact[0] > 0 and best_exact[1] >= 0.5:
                expected_status, expected_index = "partial", best_exact[3]
            else:
                expected_status = "clean"
                expected_index = best_exact[3] if best_exact[0] > 0 else None

            self.assertEqual(match["status"], expected_status, eval_doc.id)
            expected_corpus_id = corpus[expected_index].id if expected_index is not None else None
            self.assertEqual(match["corpus_id"], expected_corpus_id, eval_doc.id)
            if match["flagged"]:
                true_pair = overlaps[expected_index]
                self.assertAlmostEqual(match["containment"], true_pair[1], places=4)
                self.assertAlmostEqual(match["jaccard"], true_pair[2], places=4)

    def test_result_is_json_serializable_and_deterministic(self):
        evals = [doc("e1", seq("w", 0, 60)), doc("e2", seq("q", 0, 30))]
        first = sw.analyze(evals, self.corpus)
        second = sw.analyze(evals, self.corpus)

        self.assertEqual(json.dumps(first, ensure_ascii=False), json.dumps(second, ensure_ascii=False))
        self.assertEqual(
            list(first.keys()),
            [
                "tool",
                "version",
                "params",
                "eval_docs",
                "corpus_docs",
                "skipped_short_eval",
                "skipped_short_corpus",
                "summary",
                "matches",
            ],
        )
        self.assertEqual(
            list(first["matches"][0].keys()),
            [
                "eval_id",
                "eval_source",
                "status",
                "flagged",
                "containment",
                "jaccard",
                "global_containment",
                "corpus_id",
                "corpus_source",
                "matched_ngram",
                "eval_tokens",
                "corpus_tokens",
                "eval_shingles",
                "corpus_shingles",
            ],
        )

    def test_format_bar_and_report_rendering(self):
        self.assertEqual(sw.format_bar(0.0), "[----------]")
        self.assertEqual(sw.format_bar(0.75), "[########--]")
        self.assertEqual(sw.format_bar(1.0), "[##########]")

        evals = [doc(f"e{i:02d}", seq("w", 0, 60) if i < 55 else seq("q", 0, 40)) for i in range(56)]
        result = sw.analyze(evals, self.corpus)
        report = sw.format_report(result)

        self.assertIn("CONTAMINATED  55 of 56 eval docs flagged", report)
        self.assertIn("... and 5 more flagged eval docs (use --json for all)", report)
        self.assertIn("CLEAN  1 eval doc: e55", report)
        self.assertEqual(report.count("evidence (8-gram):"), 50)


class LoaderTests(unittest.TestCase):
    def test_jsonl_auto_detects_fields_and_falls_back_for_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.jsonl"
            write_jsonl(
                path,
                [
                    {"question": "What is the capital of France", "task_id": "q-1"},
                    {"prompt": "Explain gradient clipping", "task_id": 7},
                    {"content": "Third document text here"},
                ],
            )
            docs = sw.load_documents(str(path), role="eval")

            self.assertEqual([d.id for d in docs], ["q-1", "7", "eval-0003"])
            self.assertEqual(docs[0].tokens[:3], ("what", "is", "the"))
            self.assertEqual(docs[2].source, str(path))

    def test_explicit_fields_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.jsonl"
            write_jsonl(path, [{"raw": "some longer text for tokens", "key": 3}])

            docs = sw.load_documents(str(path), role="eval", text_field="raw", id_field="key")
            self.assertEqual(docs[0].id, "3")

            with self.assertRaises(sw.DataError):
                sw.load_documents(str(path), role="eval", text_field="missing")
            with self.assertRaises(sw.DataError):
                sw.load_documents(str(path), role="eval", text_field="raw", id_field="missing")
            with self.assertRaises(sw.DataError):
                sw.load_documents(str(path), role="eval", text_field="key")

            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"text": "ok"}\nnot json\n', encoding="utf-8")
            with self.assertRaises(sw.DataError) as ctx:
                sw.load_documents(str(bad), role="eval")
            self.assertIn(":2", str(ctx.exception))

            array = Path(tmp) / "array.jsonl"
            array.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(sw.DataError):
                sw.load_documents(str(array), role="eval")

            with self.assertRaises(sw.DataError):
                sw.load_documents(str(Path(tmp) / "nope.jsonl"), role="eval")

    def test_plain_text_one_document_per_non_empty_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("First line with words\n\nSecond line with words\n", encoding="utf-8")
            docs = sw.load_documents(str(path), role="eval")
            self.assertEqual([d.id for d in docs], ["eval-0001", "eval-0002"])
            self.assertEqual(docs[1].tokens, ("second", "line", "with", "words"))

            with self.assertRaises(sw.DataError):
                sw.load_documents(str(path), role="eval", text_field="text")

    def test_empty_file_returns_no_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("\n\n", encoding="utf-8")
            self.assertEqual(sw.load_documents(str(path), role="eval"), [])


class CliTests(unittest.TestCase):
    def test_end_to_end_json_text_fail_on_leak_and_clean_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            evals = Path(tmp) / "eval.jsonl"
            write_jsonl(
                corpus,
                [
                    {"id": "c1", "text": seq("w", 0, 40)},
                    {"id": "c2", "text": seq("y", 0, 40)},
                ],
            )
            write_jsonl(
                evals,
                [
                    {"id": "e1", "text": seq("w", 0, 40)},
                    {"id": "e2", "text": seq("q", 0, 40)},
                ],
            )

            code, out, err = run_cli([str(evals), "--corpus", str(corpus)])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("CONTAMINATED  1 of 2 eval docs flagged", out)
            self.assertIn("verbatim", out)
            self.assertIn("CLEAN  1 eval doc: e2", out)

            code, out, err = run_cli([str(evals), "--corpus", str(corpus), "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["tool"], "shinglewatch")
            self.assertEqual(payload["version"], sw.__version__)
            self.assertEqual(payload["summary"]["flagged"], 1)
            self.assertEqual([m["eval_id"] for m in payload["matches"]], ["e1", "e2"])
            self.assertEqual(payload["matches"][0]["status"], "verbatim")
            self.assertEqual(payload["matches"][1]["status"], "clean")

            code, out, _ = run_cli([str(evals), "--corpus", str(corpus), "--fail-on-leak"])
            self.assertEqual(code, 2)
            self.assertIn("CONTAMINATED", out)

            clean_eval = Path(tmp) / "clean.jsonl"
            write_jsonl(clean_eval, [{"id": "e2", "text": seq("q", 0, 40)}])
            code, out, err = run_cli([str(clean_eval), "--corpus", str(corpus), "--fail-on-leak"])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("CONTAMINATED  0 of 1 eval docs flagged", out)

    def test_custom_fields_and_multiple_corpus_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus_a = Path(tmp) / "first.jsonl"
            corpus_b = Path(tmp) / "second.jsonl"
            evals = Path(tmp) / "eval.jsonl"
            write_jsonl(corpus_a, [{"key": "a-1", "raw": seq("a", 0, 40)}])
            write_jsonl(corpus_b, [{"key": "b-1", "raw": seq("b", 0, 40)}])
            write_jsonl(evals, [{"qid": 9, "body": seq("b", 0, 40)}])

            code, out, err = run_cli(
                [
                    str(evals),
                    "--corpus",
                    str(corpus_a),
                    "--corpus",
                    str(corpus_b),
                    "--text-field",
                    "body",
                    "--id-field",
                    "qid",
                    "--corpus-text-field",
                    "raw",
                    "--corpus-id-field",
                    "key",
                    "--json",
                ]
            )
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            match = payload["matches"][0]
            self.assertEqual(match["eval_id"], "9")
            self.assertEqual(match["corpus_id"], "b-1")
            self.assertEqual(match["corpus_source"], str(corpus_b))
            self.assertEqual(match["status"], "verbatim")
            self.assertEqual(payload["corpus_docs"], 2)

    def test_plain_text_cli_and_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "train.txt"
            evals = Path(tmp) / "queries.txt"
            corpus.write_text(seq("t", 0, 30) + "\n" + seq("u", 0, 30) + "\n", encoding="utf-8")
            evals.write_text(seq("t", 0, 30) + "\n" + seq("v", 0, 30) + "\n", encoding="utf-8")

            first = run_cli([str(evals), "--corpus", str(corpus), "--json"])
            second = run_cli([str(evals), "--corpus", str(corpus), "--json"])
            self.assertEqual(first, second)
            payload = json.loads(first[1])
            self.assertEqual(payload["matches"][0]["eval_id"], "eval-0001")
            self.assertEqual(payload["matches"][0]["corpus_id"], "train-0001")
            self.assertEqual(payload["summary"]["flagged"], 1)
            self.assertEqual(payload["summary"]["clean"], 1)

    def test_cli_error_paths_return_one_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            evals = Path(tmp) / "eval.jsonl"
            write_jsonl(corpus, [{"id": "c1", "text": seq("w", 0, 20)}])
            write_jsonl(evals, [{"id": "e1", "text": seq("w", 0, 20)}])

            cases = [
                ([str(Path(tmp) / "missing.jsonl"), "--corpus", str(corpus)], "file not found"),
                ([str(evals), "--corpus", str(corpus), "--hashes", "10", "--bands", "3"], "divisible"),
                ([str(evals), "--corpus", str(corpus), "--threshold", "1.5"], "between 0 and 1"),
                ([str(evals), "--corpus", str(corpus), "--bogus"], "unrecognized arguments"),
                ([str(evals)], "required"),
            ]
            for argv, needle in cases:
                code, out, err = run_cli(argv)
                self.assertEqual(code, 1, argv)
                self.assertEqual(out, "", argv)
                self.assertIn(needle, err, argv)
                self.assertNotIn("Traceback", err, argv)

            short = Path(tmp) / "short.jsonl"
            write_jsonl(short, [{"id": "s", "text": "one two"}])
            code, out, err = run_cli([str(short), "--corpus", str(corpus)])
            self.assertEqual((code, out), (1, ""))
            self.assertIn("at least 8 tokens", err)

            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("\n", encoding="utf-8")
            code, out, err = run_cli([str(empty), "--corpus", str(corpus)])
            self.assertEqual(code, 1)
            self.assertIn("no documents found", err)

            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"text": "this is fine"}\n{oops\n', encoding="utf-8")
            code, out, err = run_cli([str(evals), "--corpus", str(bad)])
            self.assertEqual(code, 1)
            self.assertIn("invalid JSON", err)

    def test_non_ascii_report_survives_narrow_stdout_encoding(self):
        cjk_text = " ".join(["模型", "训练", "数据", "污染", "检测", "方法", "评估", "基准", "结果", "分析", "实验", "报告"])
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            evals = Path(tmp) / "eval.jsonl"
            write_jsonl(corpus, [{"id": "语料-1", "text": cjk_text}])
            write_jsonl(evals, [{"id": "评测-1", "text": cjk_text}])
            env = dict(os.environ, PYTHONIOENCODING="cp1252")
            script = str(ROOT / "shinglewatch.py")

            text_run = subprocess.run(
                [sys.executable, script, str(evals), "--corpus", str(corpus)],
                capture_output=True,
                env=env,
            )
            self.assertEqual(text_run.returncode, 0, text_run.stderr.decode("cp1252", errors="replace"))
            decoded = text_run.stdout.decode("cp1252")
            self.assertIn("CONTAMINATED  1 of 1 eval docs flagged", decoded)
            self.assertIn("verbatim", decoded)

            json_run = subprocess.run(
                [sys.executable, script, str(evals), "--corpus", str(corpus), "--json"],
                capture_output=True,
                env=env,
            )
            self.assertEqual(json_run.returncode, 0, json_run.stderr.decode("cp1252", errors="replace"))
            payload = json.loads(json_run.stdout.decode("ascii"))
            self.assertEqual(payload["matches"][0]["eval_id"], "评测-1")
            self.assertEqual(payload["matches"][0]["status"], "verbatim")

    def test_bundled_examples_match_documented_summary(self):
        eval_path = ROOT / "examples" / "eval.jsonl"
        corpus_path = ROOT / "examples" / "corpus.jsonl"

        code, out, err = run_cli([str(eval_path), "--corpus", str(corpus_path), "--json"])
        self.assertEqual((code, err), (0, ""))
        payload = json.loads(out)
        self.assertEqual(
            payload["summary"],
            {
                "evaluated": 4,
                "flagged": 3,
                "verbatim": 1,
                "near": 1,
                "partial": 1,
                "clean": 1,
                "flagged_share": 0.75,
            },
        )
        statuses = {m["eval_id"]: m["status"] for m in payload["matches"]}
        self.assertEqual(
            statuses,
            {
                "eval-0001": "verbatim",
                "eval-0002": "near",
                "eval-0003": "partial",
                "eval-0004": "clean",
            },
        )

        code, text, err = run_cli([str(eval_path), "--corpus", str(corpus_path)])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("CONTAMINATED  3 of 4 eval docs flagged  (1 verbatim, 1 near, 1 partial)  [########--]  75.0%", text)
        self.assertIn("evidence (8-gram): \"instruction tuning teaches a pretrained language model to\"", text)
        self.assertIn("CLEAN  1 eval doc: eval-0004", text)

        code, _, _ = run_cli([str(eval_path), "--corpus", str(corpus_path), "--fail-on-leak"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
