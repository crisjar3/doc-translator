from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from doc_translator.models import Segment
from doc_translator.providers import OfflineNllbProvider, ProviderError, split_translation_units


class FakeTranslation:
    def __init__(self, tokens):
        self.hypotheses = [tokens]


class FakeTranslator:
    def __init__(self, empty: bool = False):
        self.calls = []
        self.empty = empty

    def translate_batch(self, tokenized_sources, target_prefix, **kwargs):
        self.calls.append((tokenized_sources, target_prefix, kwargs))
        if self.empty:
            return [FakeTranslation([prefix[0]]) for prefix in target_prefix]
        return [
            FakeTranslation([prefix[0], "Hola", "mundo"])
            for prefix in target_prefix
        ]


class FakeTokenizer:
    def encode(self, text):
        return text.split()

    def convert_ids_to_tokens(self, ids):
        return [f"tok:{item}" for item in ids]

    def convert_tokens_to_ids(self, tokens):
        return tokens

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_offline_nllb_provider_translates_with_target_prefix(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    translator = FakeTranslator()
    provider = OfflineNllbProvider(
        model_dir=model_dir,
        tokenizer_name="fake-tokenizer",
        source_language="eng_Latn",
        target_language="spa_Latn",
        device="cpu",
        compute_type="int8",
    )
    provider._translator = translator
    provider._tokenizer = FakeTokenizer()
    segments = [Segment(id="s1", job_id="job", text="Hello world", location="p1")]

    results = provider.translate_segments(segments)

    assert results[0].translated_text == "Hola mundo"
    assert translator.calls[0][1] == [["spa_Latn"]]
    assert translator.calls[0][2]["no_repeat_ngram_size"] == 4
    assert translator.calls[0][2]["repetition_penalty"] > 1


def test_offline_provider_translates_long_segments_as_sentence_units(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    translator = FakeTranslator()
    provider = OfflineNllbProvider(model_dir=model_dir, target_language="spa_Latn", device="cpu")
    provider._translator = translator
    provider._tokenizer = FakeTokenizer()
    segment = Segment(
        id="s1",
        job_id="job",
        text="First complete sentence. Second complete sentence.",
        location="p1",
    )

    result = provider.translate_segments([segment])[0]

    assert len(translator.calls[0][0]) == 2
    assert result.translated_text == "Hola mundo Hola mundo"
    assert result.provider_metadata["translation_units"] == 2


def test_offline_nllb_provider_keeps_source_when_translation_is_empty(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    provider = OfflineNllbProvider(model_dir=model_dir, target_language="spa_Latn", device="cpu")
    provider._translator = FakeTranslator(empty=True)
    provider._tokenizer = FakeTokenizer()
    segment = Segment(id="s1", job_id="job", text="(Estimation Unit)", location="p1")

    result = provider.translate_segments([segment])[0]

    assert result.translated_text == "(Estimation Unit)"


def test_offline_nllb_provider_model_key_includes_cache_inputs(tmp_path):
    provider = OfflineNllbProvider(
        model_dir=tmp_path / "model",
        tokenizer_name="tok",
        source_language="eng_Latn",
        target_language="spa_Latn",
        device="auto",
        compute_type="int8",
    )

    assert "eng_Latn->spa_Latn" in provider.model
    assert "int8" in provider.model
    assert str((tmp_path / "model").resolve()) in provider.model


def test_offline_nllb_provider_reports_missing_model_dir(tmp_path):
    provider = OfflineNllbProvider(model_dir=tmp_path / "missing")

    with pytest.raises(ProviderError, match="Offline model directory"):
        provider._get_translator()


def test_offline_nllb_provider_prefers_local_tokenizer_files(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    provider = OfflineNllbProvider(model_dir=model_dir)

    assert provider._tokenizer_source() == str(model_dir)


def test_offline_provider_loads_sentencepiece_path_without_mistral_regex_fix(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    calls = []

    class ProbeTokenizer(FakeTokenizer):
        def encode(self, text):
            return ["eng_Latn", "\u2581Hello", "\u2581world", ".", "</s>"]

        def convert_ids_to_tokens(self, ids):
            return ids

        def decode(self, ids, skip_special_tokens=True):
            return "Hello world."

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append((source, kwargs))
            return ProbeTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=AutoTokenizer))
    provider = OfflineNllbProvider(model_dir=model_dir, tokenizer_name="probe")

    provider._get_tokenizer()

    assert calls[0][1]["use_fast"] is False
    assert "fix_mistral_regex" not in calls[0][1]


def test_offline_provider_rejects_broken_whitespace_tokenizer(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    class BrokenTokenizer(FakeTokenizer):
        def encode(self, text):
            return ["H", "ello", "\u0120", "world"]

        def convert_ids_to_tokens(self, ids):
            return ids

        def decode(self, ids, skip_special_tokens=True):
            return "Hello\u0120world"

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(source, **kwargs):
            return BrokenTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=AutoTokenizer))
    provider = OfflineNllbProvider(model_dir=model_dir, tokenizer_name="probe")

    with pytest.raises(ProviderError, match="whitespace tokens"):
        provider._get_tokenizer()


def test_translation_units_join_pdf_line_hyphenation_and_keep_sentences():
    units = split_translation_units(
        "A founda\u2010\n"
        "tion is required. The second sentence must also be translated."
    )

    assert units == [
        "A foundation is required.",
        "The second sentence must also be translated.",
    ]
