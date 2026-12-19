import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

import justhtml.__main__ as cli


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv, stdin_text=""):
        stdout = StringIO()
        stderr = StringIO()

        old_argv = sys.argv
        old_stdin = sys.stdin
        try:
            sys.argv = ["justhtml", *argv]
            sys.stdin = StringIO(stdin_text)
            with redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    cli.main()
                except SystemExit as e:
                    return e.code, stdout.getvalue(), stderr.getvalue()
            return 0, stdout.getvalue(), stderr.getvalue()
        finally:
            sys.argv = old_argv
            sys.stdin = old_stdin

    def test_help(self):
        code, out, err = self._run_cli(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("usage: justhtml", out)
        self.assertIn("--selector", out)
        self.assertIn("--format", out)
        self.assertIn("--cleanup", out)
        self.assertIn("--strict", out)
        self.assertEqual(err, "")

    def test_version(self):
        code, out, err = self._run_cli(["--version"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("justhtml "))
        self.assertEqual(err, "")

    def test_no_args_prints_help_and_exits_1(self):
        code, out, err = self._run_cli([])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("usage: justhtml", err)

    def test_stdin_html_default_format_html(self):
        html = "<p>Hello <b>world</b></p>"
        code, out, err = self._run_cli(["-"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertIn("<p>", out)
        self.assertIn("Hello", out)
        self.assertIn("world", out)
        self.assertEqual(err, "")

    def test_format_html_preserves_preformatted_text(self):
        html = "<pre><code>a</code>-&gt;<code>b</code></pre>"
        code, out, err = self._run_cli(["-", "--format", "html"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        # Pretty-printing should not inject whitespace/newlines inside <pre>.
        self.assertIn("</code>-&gt;<code>", out)

    def test_fragment_parsing_does_not_insert_document_wrappers(self):
        html = "<li>Hi</li>"
        code, out, err = self._run_cli(["-", "--fragment"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "<li>Hi</li>\n")

    def test_fragment_parsing_preserves_unwrapped_template_contents(self):
        code, out, err = self._run_cli(["-", "--fragment"], stdin_text="<template>x</template>")
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "x\n")

    def test_cleanup_unwraps_anchor_and_drops_empty_img(self):
        html = '<a href="javascript:alert(1)">Link</a><img src="">'
        code, out, err = self._run_cli(["-", "--fragment", "--cleanup"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "Link\n")

    def test_cleanup_unsafe_keeps_href_but_drops_empty_img(self):
        html = '<a href="javascript:alert(1)">Link</a><img src="">'
        code, out, err = self._run_cli(["-", "--fragment", "--cleanup", "--unsafe"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, '<a href="javascript:alert(1)">Link</a>\n')

    def test_stdin_non_utf8_bytes_does_not_crash(self):
        stdout = StringIO()
        stderr = StringIO()

        old_argv = sys.argv
        old_stdin = sys.stdin
        try:
            sys.argv = ["justhtml", "-", "--format", "text"]
            sys.stdin = TextIOWrapper(BytesIO(b"<p>Hello</p>\xfc"), encoding="utf-8", errors="strict")
            with redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    cli.main()
                except SystemExit as e:
                    self.assertEqual(e.code, 0)
                    self.assertIn("Hello", stdout.getvalue())
                    return
            self.assertIn("Hello", stdout.getvalue())
        finally:
            sys.argv = old_argv
            sys.stdin = old_stdin

    def test_selector_text_multiple_matches(self):
        html = "<article><p>Hi <b>there</b></p><p>Bye</p></article>"
        code, out, err = self._run_cli(["-", "--selector", "p", "--format", "text"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hi there\nBye\n")
        self.assertEqual(err, "")

    def test_format_text_separator_blocks_only(self):
        html = "<p>hi</p><p>Hello <b>world</b></p>"
        code, out, err = self._run_cli(
            ["-", "--format", "text", "--separator", "\n", "--separator-blocks-only"],
            stdin_text=html,
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "hi\nHello world\n")
        self.assertEqual(err, "")

    def test_safe_defaults_across_output_formats(self):
        source = (
            '<p style="color:red" onclick="x">Hello <a href="https://example.test/">reader</a></p>'
            "<script>hidden</script>"
        )
        expected = {
            "html": '<p>Hello <a href="https://example.test/">reader</a></p>',
            "markdown": "Hello [reader](https://example.test/)",
            "text": "Hello reader",
        }
        for output_format, value in expected.items():
            with self.subTest(output_format=output_format):
                result = self._run_cli(["-", "--fragment", "--format", output_format], stdin_text=source)
                assert result == (0, value + "\n", "")

    def test_format_text_sanitizes_by_default(self):
        html = "<p>Hello<script>alert(1)</script>World</p>"
        code, out, err = self._run_cli(["-", "--format", "text"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "Hello World\n")

    def test_format_text_unsafe_includes_script_text(self):
        html = "<p>Hello<script>alert(1)</script>World</p>"
        code, out, err = self._run_cli(["-", "--format", "text", "--unsafe"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "Hello alert(1) World\n")

    def test_selector_text_first(self):
        html = "<article><p>Hi <b>there</b></p><p>Bye</p></article>"
        code, out, err = self._run_cli(
            ["-", "--selector", "p", "--format", "text", "--first"],
            stdin_text=html,
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hi there\n")
        self.assertEqual(err, "")

    def test_selector_markdown(self):
        html = "<article><p>Hello <b>world</b></p></article>"
        code, out, err = self._run_cli(
            [
                "-",
                "--selector",
                "article",
                "--allow-tags",
                ",, article,,",
                "--format",
                "markdown",
            ],
            stdin_text=html,
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hello **world**\n")
        self.assertEqual(err, "")

    def test_selector_no_matches_exits_1(self):
        html = "<p>Hello</p>"
        code, out, err = self._run_cli(["-", "--selector", ".does-not-exist"], stdin_text=html)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertEqual(err, "")

    def test_invalid_selector_exits_2_and_writes_stderr(self):
        html = "<p>Hello</p>"
        code, out, err = self._run_cli(["-", "--selector", "["], stdin_text=html)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertNotEqual(err, "")

    def test_empty_options_and_ambiguous_safety_flags_do_not_emit_content(self):
        for options in (["--selector", ""], ["--output", ""], ["--uns"], ["--unsafe", "--allow-tags", "p"]):
            with self.subTest(options=options):
                code, out, err = self._run_cli(["-", *options], stdin_text="<p>sample</p>")
                assert code == 2
                assert not out
                assert err and "sample" not in err

    def test_file_errors_are_reported_without_tracebacks(self):
        with TemporaryDirectory() as directory:
            for args in ([str(Path(directory) / "missing")], ["-", "--output", directory]):
                with self.subTest(args=args):
                    code, out, err = self._run_cli(args, stdin_text="sample")
                    assert code == 1
                    assert not out
                    assert "justhtml: cannot" in err
                    assert "Traceback" not in err

    def test_output_is_preserved_when_serialization_fails(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "output"
            path.write_text("original", encoding="utf-8")
            with (
                patch("justhtml.dom.Node.to_html", side_effect=ValueError("serialization failed")),
                self.assertRaises(ValueError),
            ):
                self._run_cli(["-", "--output", str(path)], stdin_text="sample")
            assert path.read_text(encoding="utf-8") == "original"

    def test_file_input_path(self):
        html = "<p>Hello</p>"
        with NamedTemporaryFile("w+", suffix=".html") as f:
            f.write(html)
            f.flush()
            code, out, err = self._run_cli([f.name, "--format", "text"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hello\n")
        self.assertEqual(err, "")

    def test_output_writes_to_file_and_not_stdout(self):
        html = "<p>Hello</p>"
        with NamedTemporaryFile("r+", suffix=".txt") as out_file:
            code, out, err = self._run_cli(["-", "--format", "text", "--output", out_file.name], stdin_text=html)
            self.assertEqual(code, 0)
            self.assertEqual(out, "")
            self.assertEqual(err, "")
            out_file.seek(0)
            self.assertEqual(out_file.read(), "Hello\n")

    def test_separator_changes_text_joining(self):
        html = "<p>Hello <b>world</b></p>"
        code, out, err = self._run_cli(["-", "--format", "text", "--separator", "|"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hello|world\n")
        self.assertEqual(err, "")

    def test_no_strip_preserves_whitespace(self):
        html = "<p>  Hello  <b>world</b>  </p>"
        code, out, err = self._run_cli(["-", "--format", "text", "--separator", "|", "--no-strip"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(out, "  Hello  |world|  \n")
        self.assertEqual(err, "")

    def test_no_strip_with_default_separator(self):
        html = "<p>Hello<b>world</b></p>"
        code, out, err = self._run_cli(["-", "--format", "text", "--no-strip"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertEqual(out, "Hello world\n")
        self.assertEqual(err, "")

    def test_strict_valid_html_exits_0(self):
        html = "<!DOCTYPE html><html><head></head><body><p>Hello</p></body></html>"
        code, out, err = self._run_cli(["-", "--strict"], stdin_text=html)
        self.assertEqual(code, 0)
        self.assertIn("<p>", out)
        self.assertEqual(err, "")

    def test_strict_invalid_html_exits_2_and_writes_stderr(self):
        html = "</b>"
        code, out, err = self._run_cli(["-", "--strict", "--fragment"], stdin_text=html)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertNotEqual(err, "")
