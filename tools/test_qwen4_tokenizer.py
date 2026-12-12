import unittest

from strata_tokenizer import BYTE_TO_UNICODE, QWEN35_PATTERN, Tokenizer


def mapped(text):
    return "".join(BYTE_TO_UNICODE[b] for b in text.encode("utf-8"))


class Qwen4TokenizerTests(unittest.TestCase):
    def test_qwen4_uses_qwen35_split_and_ignores_merges_for_whole_piece(self):
        a, b, c = mapped("a"), mapped("b"), mapped("c")
        whole, ab = mapped("abc"), mapped("ab")
        qwen4 = Tokenizer([whole, ab, a, b, c], [a + " " + b], pre="qwen4")
        qwen35 = Tokenizer([whole, ab, a, b, c], [a + " " + b], pre="qwen35")

        self.assertTrue(qwen4.ignore_merges)
        self.assertFalse(qwen35.ignore_merges)
        self.assertEqual(qwen4.pre_pattern, QWEN35_PATTERN)
        self.assertEqual(qwen4.encode("abc"), [0])
        self.assertEqual(qwen35.encode("abc"), [1, 4])
        self.assertEqual(qwen4.decode(qwen4.encode("abc")), "abc")


if __name__ == "__main__":
    unittest.main()
