from __future__ import annotations

import json
import re
from pathlib import Path
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .models import Segment, TranslationResult
from .quality import translation_quality_issues


class ProviderError(RuntimeError):
    retryable: bool

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class TranslatorProvider(Protocol):
    name: str
    model: str

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        ...


SYSTEM_PROMPT = """You are a professional document translator.
Translate from the source language into neutral Latin American Spanish.
Preserve numbers, URLs, citations, placeholders, product names, code, and proper nouns.
Return only valid JSON with this shape:
{"translations":[{"id":"segment id","text":"translated text"}]}
Do not add explanations."""


@dataclass(slots=True)
class OpenAICompatibleProvider:
    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: int = 90
    max_retries: int = 1

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        payload = self._payload(segments)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                content = self._post_chat_completion(payload)
                return parse_translation_response(content, segments)
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable:
                    raise
            except Exception as exc:  # pragma: no cover - defensive network boundary
                last_error = exc
        raise ProviderError(f"{self.name} failed after retries: {last_error}", retryable=True)

    def _payload(self, segments: list[Segment]) -> dict:
        user_payload = {
            "segments": [
                {
                    "id": segment.id,
                    "text": segment.text,
                    "context": segment.context,
                    "location": segment.location,
                }
                for segment in segments
            ]
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "stream": False,
            "temperature": 0.2,
        }

    def _post_chat_completion(self, payload: dict) -> str:
        if not self.api_key and self.name == "deepseek":
            raise ProviderError("DEEPSEEK_API_KEY is required for DeepSeek.", retryable=False)

        url = self.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
            raise ProviderError(f"{self.name} HTTP {exc.code}: {exc.reason}", retryable=retryable)
        except urllib.error.URLError as exc:
            raise ProviderError(f"{self.name} connection error: {exc.reason}", retryable=True)

        parsed = json.loads(raw)
        try:
            return parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name} returned an unexpected response shape.", retryable=True) from exc


class DeepSeekProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-pro",
        base_url: str = "https://api.deepseek.com",
    ):
        super().__init__(name="deepseek", base_url=base_url, api_key=api_key, model=model)


class LocalOpenAIProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.1",
        api_key: str = "local",
    ):
        super().__init__(name="local", base_url=base_url, api_key=api_key, model=model, timeout_seconds=120)


class SentencePieceNllbTokenizer:
    def __init__(self, model_path: Path, source_language: str):
        try:
            import sentencepiece as spm  # type: ignore
        except ImportError as exc:
            raise ProviderError(
                "sentencepiece is required for offline NLLB translation.",
                retryable=False,
            ) from exc
        self.processor = spm.SentencePieceProcessor(model_file=str(model_path))
        self.source_language = source_language

    def encode(self, text: str) -> list[str]:
        pieces = self.processor.encode(text, out_type=str)
        return [self.source_language, *pieces, "</s>"]

    def convert_ids_to_tokens(self, values):
        return list(values)

    def convert_tokens_to_ids(self, values):
        return list(values)

    def decode(self, pieces, skip_special_tokens: bool = True) -> str:
        filtered = [
            piece
            for piece in pieces
            if piece not in {"<s>", "</s>", "<pad>"}
            and not (len(piece) == 8 and piece[3] == "_" and piece[:3].isalpha())
        ]
        return self.processor.decode(filtered)


class OfflineNllbProvider:
    name = "offline_mt"
    decoding_version = "decode-v2"

    def __init__(
        self,
        model_dir: str | Path = "models/nllb-200-distilled-600M-ct2",
        tokenizer_name: str = "facebook/nllb-200-distilled-600M",
        source_language: str = "eng_Latn",
        target_language: str = "spa_Latn",
        device: str = "auto",
        compute_type: str = "int8",
    ):
        self.model_dir = Path(model_dir)
        self.tokenizer_name = tokenizer_name
        self.source_language = source_language
        self.target_language = target_language
        self.device = device
        self.compute_type = compute_type
        self.model = (
            f"nllb-ct2:{self.model_dir.resolve()}:{self.tokenizer_name}:"
            f"{self.source_language}->{self.target_language}:{self.device}:{self.compute_type}:"
            f"{self.decoding_version}"
        )
        self._translator = None
        self._tokenizer = None
        self._actual_device = None

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        if not segments:
            return []

        translator = self._get_translator()
        tokenizer = self._get_tokenizer()
        units: list[tuple[Segment, str]] = []
        for segment in segments:
            chunks = split_translation_units(segment.text)
            units.extend((segment, chunk) for chunk in chunks)
        tokenized_sources = [
            tokenizer.convert_ids_to_tokens(tokenizer.encode(source_text))
            for _segment, source_text in units
        ]
        target_prefix = [[self.target_language] for _ in units]
        decoding_options = self._decoding_options(tokenized_sources)
        try:
            results = translator.translate_batch(
                tokenized_sources,
                target_prefix=target_prefix,
                **decoding_options,
            )
        except RuntimeError as exc:
            if self._can_retry_on_cpu(exc):
                self._translator = None
                self.device = "cpu"
                translator = self._get_translator()
                results = translator.translate_batch(
                    tokenized_sources,
                    target_prefix=target_prefix,
                    **decoding_options,
                )
            else:
                raise
        if len(results) != len(units):
            raise ProviderError(
                f"Offline translator returned {len(results)} result(s) for {len(units)} translation unit(s).",
                retryable=False,
            )

        translated_units: dict[str, list[str]] = {segment.id: [] for segment in segments}
        for (segment, source_unit), result in zip(units, results):
            tokens = result.hypotheses[0]
            if tokens and tokens[0] == self.target_language:
                tokens = tokens[1:]
            translated = tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True)
            translated = translated.strip()
            if not translated:
                translated = source_unit
            issues = translation_quality_issues(source_unit, translated)
            if issues:
                raise ProviderError(
                    f"Offline translation quality gate rejected segment {segment.id}: "
                    + "; ".join(issues),
                    retryable=False,
                )
            translated_units[segment.id].append(translated)

        translations: list[TranslationResult] = []
        for segment in segments:
            translated = " ".join(translated_units[segment.id]).strip() or segment.text
            issues = translation_quality_issues(segment.text, translated)
            if issues:
                raise ProviderError(
                    f"Offline translation quality gate rejected segment {segment.id}: "
                    + "; ".join(issues),
                    retryable=False,
                )
            translations.append(
                TranslationResult(
                    segment_id=segment.id,
                    translated_text=translated,
                    provider_metadata={
                        "actual_device": self._actual_device or self.device,
                        "decoding_version": self.decoding_version,
                        "translation_units": len(translated_units[segment.id]),
                    },
                )
            )
        return translations

    def _decoding_options(self, tokenized_sources: list[list[str]]) -> dict:
        longest_source = max((len(tokens) for tokens in tokenized_sources), default=1)
        max_decoding_length = min(1024, max(96, int(longest_source * 1.6) + 32))
        return {
            "beam_size": 2,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 4,
            "disable_unk": True,
            "max_input_length": 1024,
            "max_decoding_length": max_decoding_length,
            "max_batch_size": 64,
            "batch_type": "examples",
        }

    def _get_translator(self):
        if self._translator is not None:
            return self._translator
        if not self.model_dir.exists():
            raise ProviderError(
                f"Offline model directory does not exist: {self.model_dir}. "
                "Run scripts/download_offline_model.ps1 first.",
                retryable=False,
            )
        try:
            import ctranslate2  # type: ignore
        except ImportError as exc:
            raise ProviderError(
                "ctranslate2 is not installed. Install offline dependencies first.",
                retryable=False,
            ) from exc

        device_candidates = self._device_candidates()
        last_error: Exception | None = None
        for device in device_candidates:
            try:
                self._translator = ctranslate2.Translator(
                    str(self.model_dir),
                    device=device,
                    compute_type=self.compute_type,
                )
                self._actual_device = device
                return self._translator
            except Exception as exc:  # pragma: no cover - hardware dependent
                last_error = exc
        raise ProviderError(f"Could not load offline NLLB model: {last_error}", retryable=False)

    def _get_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        tokenizer_source = self._tokenizer_source()
        sentencepiece_model = Path(tokenizer_source) / "sentencepiece.bpe.model"
        if sentencepiece_model.exists():
            self._tokenizer = SentencePieceNllbTokenizer(
                sentencepiece_model,
                self.source_language,
            )
            self._validate_tokenizer(self._tokenizer)
            return self._tokenizer
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ProviderError(
                "transformers and sentencepiece are required for offline NLLB translation.",
                retryable=False,
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            src_lang=self.source_language,
            use_fast=False,
        )
        self._validate_tokenizer(self._tokenizer)
        return self._tokenizer

    def _validate_tokenizer(self, tokenizer) -> None:
        probe = "Hello world."
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(probe))
        decoded = tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True)
        if "\u0120" in tokens or "\u0120" in decoded or "\u2581" in decoded:
            raise ProviderError(
                "NLLB tokenizer produced incompatible whitespace tokens. "
                "Use the SentencePiece tokenizer files from the converted NLLB model.",
                retryable=False,
            )

    def _device_candidates(self) -> list[str]:
        if self.device == "auto":
            return ["cuda", "cpu"]
        if self.device == "cuda":
            return ["cuda", "cpu"]
        return [self.device]

    def _can_retry_on_cpu(self, exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return self._actual_device == "cuda" and any(
            marker in message for marker in ["cuda", "cublas", "cudnn", "library"]
        )

    def _tokenizer_source(self) -> str:
        explicit = Path(self.tokenizer_name)
        if explicit.exists():
            return str(explicit)
        local_tokenizer_config = self.model_dir / "tokenizer_config.json"
        if self.tokenizer_name == "facebook/nllb-200-distilled-600M" and local_tokenizer_config.exists():
            return str(self.model_dir)
        return self.tokenizer_name


def split_translation_units(text: str, max_chars: int = 420) -> list[str]:
    cleaned = re.sub(
        r"(?<=\w)[\u00ad\u2010\u2011\u2012-]\s*\n\s*(?=\w)",
        "",
        text.replace("\r", "\n"),
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return [text]

    sentences = re.split(
        r"(?<=[.!?])\s+(?=(?:[\"'([{]*[A-Z0-9\u00bf\u00a1]))",
        cleaned,
    )
    units: list[str] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            units.append(sentence)
            continue
        units.extend(split_long_translation_unit(sentence, max_chars))
    return units or [cleaned]


def split_long_translation_unit(text: str, max_chars: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_length + added > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_length = 0
        current.append(word)
        current_length += len(word) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


@dataclass(slots=True)
class FakeProvider:
    prefix: str = "ES: "
    name: str = "fake"
    model: str = "fake-model"

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        return [
            TranslationResult(segment_id=segment.id, translated_text=f"{self.prefix}{segment.text}")
            for segment in segments
        ]


def parse_translation_response(content: str, segments: list[Segment]) -> list[TranslationResult]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise ProviderError("Provider did not return JSON.", retryable=True)
        try:
            data = json.loads(content[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ProviderError("Provider returned invalid JSON.", retryable=True) from exc

    translations = data.get("translations")
    if not isinstance(translations, list):
        raise ProviderError("Provider JSON is missing translations list.", retryable=True)

    expected = {segment.id for segment in segments}
    results: list[TranslationResult] = []
    seen: set[str] = set()
    for item in translations:
        if not isinstance(item, dict):
            continue
        segment_id = str(item.get("id", ""))
        text = item.get("text")
        if segment_id in expected and isinstance(text, str):
            seen.add(segment_id)
            results.append(TranslationResult(segment_id=segment_id, translated_text=text))

    missing = expected - seen
    if missing:
        raise ProviderError(f"Provider response missing {len(missing)} segment(s).", retryable=True)
    return results
