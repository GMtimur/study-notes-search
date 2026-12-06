import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from search_notes import load_notes, retrieve, select_ids


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.chunks = load_notes(Path("examples/notes"))

    def test_exact_source(self):
        results = retrieve("Что показывает доверительный интервал?", self.chunks)
        self.assertEqual((results[0].file, results[0].line), ("experiments.md", 5))
        self.assertIn("Доверительный интервал", results[0].quote)

    def test_no_invented_matches(self):
        self.assertEqual(retrieve("график электрички", self.chunks), [])

    def test_no_invented_citations(self):
        hits = retrieve("золотого сечения", self.chunks)
        for data in ({"ids": [0]}, {"ids": [True]}, {"ids": [1, 1]}, {"ids": [200]},
                     {"ids": [1], "answer": "не проверено"}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                select_ids(hits, data)
        self.assertEqual(select_ids(hits, {"ids": [1]}), [hits[0]])

    def test_skips_code_blocks(self):
        with TemporaryDirectory() as root:
            Path(root, "lab.md").write_text("# Тема\n```\nскрытая формула\n```\nпример\n", encoding="utf-8")
            self.assertEqual(retrieve("формула", load_notes(Path(root))), [])

    def test_stop_words(self):
        self.assertEqual(retrieve("что это", self.chunks), [])

    def test_stable_sort(self):
        self.assertEqual(retrieve("золотого сечения", self.chunks),
                         retrieve("золотого сечения", list(reversed(self.chunks))))


if __name__ == "__main__":
    unittest.main()
