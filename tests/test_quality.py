from doc_translator.quality import longest_repetition_run, translation_quality_issues


def test_translation_quality_detects_repeated_phrase_and_expansion():
    source = "This is a normal technical paragraph with enough words to validate its translated output safely."
    translated = "La informacion sobre " * 20

    issues = translation_quality_issues(source, translated)

    assert any("repeated phrase" in issue for issue in issues)
    assert any("length expansion" in issue for issue in issues)


def test_translation_quality_detects_tokenizer_artifacts():
    issues = translation_quality_issues("Chapter 6 Tenant routing", "Capitulo\u01206\u0120Tenant")

    assert any("tokenizer artifacts" in issue for issue in issues)


def test_repetition_detector_ignores_normal_reuse():
    run = longest_repetition_run("Los datos cambian y los datos se almacenan de manera segura.")

    assert run is None or run.repetitions < 4


def test_translation_quality_detects_probable_omitted_sentences():
    source = (
        "The first sentence establishes context. The second sentence adds an important constraint. "
        "The third sentence describes the implementation. The fourth sentence states the result."
    )
    translated = "La primera oración establece el contexto. La segunda oración indica el resultado."

    issues = translation_quality_issues(source, translated)

    assert any("omitted sentences" in issue for issue in issues)
