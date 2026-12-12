"""Native Strata text frontend contracts; no TCP listener or GPU required."""
import threading
import unittest
from unittest.mock import patch
from pathlib import Path
from serve.frontend import ChatTemplate, GemmaOutputParser, OutputParser
from serve.server import ByteTokenizer, Service, load_frontend


class GemmaTokenizer(ByteTokenizer):
    pre = "gemma4"
    SPECIALS = ["<bos>", "<turn|>", "<|channel>", "<channel|>", "<|think|>"]
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 257}


class ScriptEngine:
    max_context = 1024

    def __init__(self, tok, text):
        self.tok, self.text, self.last = tok, text, {}

    def generate(self, ids, max_new, sampling, cancel):
        produced = 0
        try:
            for token in self.tok.encode(self.text + "<turn|>", parse_special=True)[:max_new]:
                if cancel.is_set(): break
                produced += 1
                yield token
        finally:
            self.last = dict(generated=produced, prompt_tokens=len(ids), prompt_ms=10.0,
                             decode_ms=20.0, finish="stop", reused=0, hits=0, lookups=0)


class NativeFrontend(unittest.TestCase):
    def parse(self, text, size):
        parser = GemmaOutputParser()
        events = []
        for at in range(0, len(text), size): events += parser.feed(text[at:at+size])
        events += parser.finish()
        return {kind: ''.join(e.text for e in events if e.kind == kind)
                for kind in ("reasoning", "content")}

    def test_gemma_fragmented_channels(self):
        text = "<|channel>thought\n검토합니다.<channel|>정답입니다.<turn|>"
        for size in range(1, len(text)+1):
            with self.subTest(size=size):
                self.assertEqual(self.parse(text, size),
                                 {"reasoning":"검토합니다.", "content":"정답입니다."})

    def test_plain_answer_is_content(self):
        self.assertEqual(self.parse("Hello, 안녕하세요.", 1),
                         {"reasoning":"", "content":"Hello, 안녕하세요."})

    def test_empty_thought(self):
        self.assertEqual(self.parse("<|channel>thought\n<channel|>42", 1),
                         {"reasoning":"", "content":"42"})

    def test_literal_partial_tag(self):
        self.assertEqual(self.parse("Use <|channelX as text.", 1)["content"],
                         "Use <|channelX as text.")

    def test_source_template_and_native_service(self):
        tok = GemmaTokenizer()
        template = ChatTemplate(source="{{bos_token}}{% if enable_thinking %}<|think|>{% endif %}"
                                       "{% for m in messages %}{{m.content}}{% endfor %}")
        engine = ScriptEngine(tok, "<|channel>thought\n검토.<channel|>Answer.")
        svc = Service(engine, tok, template)
        messages = [{"role":"user", "content":"Hi"}]
        ids, thinking, budget = svc.prepare(messages, None, {}, 64)
        self.assertEqual(ids[0], 256)
        self.assertFalse(thinking)
        on, thinking, _ = svc.prepare(messages, None, {"enable_thinking":True}, 64)
        self.assertTrue(thinking)
        self.assertIn(260, on)
        records = list(svc.run(ids, False, None, budget, {"temperature":0}, threading.Event()))
        events = [v for kind,v in records if kind == "event"]
        self.assertEqual(''.join(e.text for e in events if e.kind == "content"), "Answer.")
        self.assertEqual(''.join(e.text for e in events if e.kind == "reasoning"), "검토.")
        self.assertEqual(svc.history[-1]["prefill_tok_s"], round(len(ids)*1000/10.0, 1))
        self.assertGreater(svc.history[-1]["decode_tok_s"], 0)
        self.assertEqual(svc.reasoning_wrap_up, "\n<channel|>")

    def test_qwen_parser_preserved(self):
        parser = OutputParser(thinking=True)
        events = parser.feed("Reason.</think>\n\nAnswer.") + parser.finish()
        self.assertEqual(''.join(e.text for e in events if e.kind == "reasoning"), "Reason.")
        self.assertEqual(''.join(e.text for e in events if e.kind == "content"), "Answer.")

    def test_original_strata_ui_assets(self):
        html = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
        self.assertIn("<title>Strata</title>", html)
        self.assertIn("st-header__brand", html)

    def test_tokenizer_uses_native_model_argument(self):
        import strata_tokenizer
        import gguf_reader
        tok = GemmaTokenizer()
        with patch.object(strata_tokenizer.Tokenizer, 'from_gguf', return_value=tok) as read, \
                patch.object(gguf_reader, 'GGUFFile') as gguf:
            gguf.return_value.metadata = {'tokenizer.chat_template':'{{bos_token}}Hello'}
            actual, template = load_frontend({'tokenizer_gguf':True,
                                             'args':['--model','selected.gguf']}, Path('.'))
            read.assert_called_once_with(Path('selected.gguf'))
            self.assertIs(actual, tok)
            self.assertEqual(template.render([], bos_token='<bos>'), '<bos>Hello')
        with self.assertRaises(ValueError):
            load_frontend({'tokenizer_gguf':True,'args':[]}, Path('.'))


if __name__ == '__main__': unittest.main()
