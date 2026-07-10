import pytest

from doc_translator.models import Segment
from doc_translator.providers import ProviderError, parse_translation_response


def test_parse_translation_response_accepts_json_wrapped_in_text():
    segments = [Segment(id="s1", job_id="job", text="Hello", location="p1", order=1)]

    results = parse_translation_response(
        'Here is JSON: {"translations":[{"id":"s1","text":"Hola"}]}',
        segments,
    )

    assert results[0].translated_text == "Hola"


def test_parse_translation_response_rejects_missing_segments():
    segments = [Segment(id="s1", job_id="job", text="Hello", location="p1", order=1)]

    with pytest.raises(ProviderError):
        parse_translation_response('{"translations":[]}', segments)

