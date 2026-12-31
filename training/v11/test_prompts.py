"""The portable V1.1 chat launcher and model must agree on prompt spelling."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vocab import ALPHABET, normalizer

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import chat_v11
    from normalize_v11 import MAPPING, normalize_prompt


class PromptTests(unittest.TestCase):
    def test_alphabet_and_mapping(self):
        ref = normalizer()
        for s in (
            ALPHABET,
            ALPHABET.upper(),
            *MAPPING,
            "“Who’s HERE?”  🇦🇺\nCAFÉ",
            "CAN\x00YOU 東京 test\tME?",
            "ne\u0301e #42  3×2 ≤ 8",
            "ＤＡＶＩＤ  ＵＮＡＩＰＯＮ",
            "🐨",
            "",
        ):
            with self.subTest(text=s):
                actual = normalize_prompt(s)
                self.assertEqual(actual, ref.normalize_str(s).strip())
                self.assertEqual(normalize_prompt(actual), actual)
                self.assertLessEqual(set(actual), set(ALPHABET))

    def test_filter(self):
        result = subprocess.run(
            [sys.executable, SCRIPTS / "normalize_v11.py"],
            input="AN🦘EXAMPLE\n東京\nHELLO!\n",
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(result.stdout, "an example\n\nhello!\n")

    def test_chat(self):
        with tempfile.TemporaryDirectory() as path:
            bundle = Path(path)
            f = bundle / "config.json"
            f.touch()
            args = ["chat_v11.py", "--engine", str(f), "--bundle", str(bundle)]
            with (
                patch.object(sys, "argv", args),
                patch.object(
                    sys, "stdin", io.StringIO("HÉLLO!\n🐨\nMy NAME?\n/reset\nØNE\n/quit\n")
                ),
                patch.object(chat_v11.subprocess, "run") as run,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                run.return_value = subprocess.CompletedProcess([], 0, "reply\n")
                chat_v11.main()
                requests = [json.loads(c.args[0][-1])["messages"] for c in run.call_args_list]
                self.assertEqual(
                    [[msg["content"] for msg in seq] for seq in requests],
                    [["hello!"], ["hello!", "reply", "my name?"], ["one"]],
                )
                self.assertIn("No supported text", errors.getvalue())
            with (
                patch.object(sys, "argv", args + ["🐨"]),
                patch.object(chat_v11.subprocess, "run") as run,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit):
                    chat_v11.main()
                run.assert_not_called()
