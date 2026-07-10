from doc_translator.batching import BatchLimits, build_batches
from doc_translator.models import Segment


def make_segment(index: int, text: str) -> Segment:
    return Segment(id=f"s{index}", job_id="job", text=text, location=f"loc{index}", order=index)


def test_build_batches_respects_char_and_count_limits():
    segments = [
        make_segment(1, "a" * 10),
        make_segment(2, "b" * 10),
        make_segment(3, "c" * 10),
        make_segment(4, "d" * 10),
    ]

    batches = build_batches(segments, BatchLimits(max_chars=25, max_segments=3))

    assert [[s.id for s in batch] for batch in batches] == [["s1", "s2"], ["s3", "s4"]]

