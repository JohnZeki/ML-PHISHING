import unittest

from features import FEATURES, extract


class ExtractTest(unittest.TestCase):
    def test_parts(self):
        row = extract("https://login.example.com/a/b.php?x=1&y=2")
        self.assertEqual(list(row), FEATURES)
        self.assertEqual(row["domain_length"], len("login.example.com"))
        self.assertEqual(row["directory_length"], len("/a/b.php"))
        self.assertEqual(row["file_length"], len("b.php"))
        self.assertEqual(row["params_length"], len("x=1&y=2"))
        self.assertEqual(row["qty_equal_params"], 2)
        self.assertEqual(
            row["length_url"],
            row["domain_length"] + row["directory_length"] + row["params_length"],
        )

    def test_missing_parts_are_minus_one(self):
        row = extract("example.com")
        self.assertEqual(row["directory_length"], -1)
        self.assertEqual(row["params_length"], -1)

    def test_ip_and_empty(self):
        self.assertEqual(extract("http://10.0.0.1/x")["domain_in_ip"], 1)
        with self.assertRaises(ValueError):
            extract("https://")


if __name__ == "__main__":
    unittest.main()
