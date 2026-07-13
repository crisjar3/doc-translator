# Doc Translator

Desktop app and CLI for translating PDF/DOCX files to Spanish while preserving layout as much as possible.

## What It Supports

- PDF with selectable text.
- DOCX with paragraphs, tables, headers, footers, footnotes, endnotes, and comments XML parts.
- Cloud providers through OpenAI-compatible `/chat/completions` endpoints: DeepSeek, GLM (Z.ai), Qwen (DashScope), and NVIDIA NIM.
- Local OpenAI-compatible providers such as Ollama or LM Studio.
- Offline NLLB translation through CTranslate2.
- SQLite job state, translation cache, QA findings, and resumable progress.
- QA reports next to the translated document.
- PDF reflow that preserves typographic hierarchy and adds continuation pages instead of shrinking or clipping text.

OCR, EPUB, PPTX, and XLSX are intentionally out of scope for V1.

## Install

```powershell
cd C:\Users\crisj\Desktop\custom\doc-translator
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py` is unavailable, use any Python 3.11+ executable.

## Configure a cloud provider

List the cloud providers and the models each one offers:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli models
.\.venv\Scripts\python.exe -m doc_translator.cli models --provider nvidia
```

Save an API key for any provider into the unified key store, then check what is configured:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli set-key --provider deepseek --api-key "YOUR_KEY"
.\.venv\Scripts\python.exe -m doc_translator.cli set-key --provider nvidia --api-key "nvapi-..."
.\.venv\Scripts\python.exe -m doc_translator.cli keys
```

Supported cloud providers: `deepseek`, `glm` (Z.ai), `qwen` (DashScope), `nvidia` (NIM). NVIDIA NIM gives free credits at [build.nvidia.com](https://build.nvidia.com/models); for Spanish output its strongest model is `deepseek-ai/deepseek-v4-pro`:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli translate .\book.pdf --out .\translated --provider nvidia --model deepseek-ai/deepseek-v4-pro
```

For a local provider:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli config --provider local --local-base-url http://localhost:11434/v1
```

For fully offline translation, install and convert the NLLB model once. The conversion step installs `torch`; runtime inference uses CTranslate2.

```powershell
.\scripts\download_offline_model.ps1
.\.venv\Scripts\python.exe -m doc_translator.cli config --provider offline_mt --offline-model-dir models/nllb-200-distilled-600M-ct2 --source-language eng_Latn --offline-target-language spa_Latn --offline-device auto --offline-compute-type int8
```

`offline_mt` uses `facebook/nllb-200-distilled-600M` converted to CTranslate2. It is private and avoids API cost, but DeepSeek is still expected to produce more natural prose for long technical books.

## Run Desktop App

```powershell
.\scripts\run_app.ps1
```

The UI supports drag-and-drop for `.pdf` and `.docx`, an output directory selector, provider configuration, progress, pause, and output folder opening.

## Run CLI

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli translate .\book.pdf --out .\translated --provider deepseek
```

During translation the CLI prints live feedback: current phase, global progress, segment counts, remaining work,
batch counts, retry count, and ETA.

Offline:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli translate .\book.pdf --out .\translated --provider offline_mt --pdf-layout reflow
```

PDF layout modes:

- `reflow` is the default. It keeps chapter headings and body typography consistent, flows body paragraphs together, and adds labeled continuation pages when Spanish needs more space.
- `fixed` keeps the original page count and positions. Blocks that cannot fit are reported instead of being forced into tiny text.

Offline NLLB uses the converted model's SentencePiece vocabulary directly. A quality gate rejects tokenizer artifacts, extreme length changes, missing results, and repeated phrase loops before translations are saved or composed.

For tests or offline smoke checks:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli translate .\sample.docx --out .\translated --provider fake
```

Monitor or resume a long-running job:

```powershell
.\.venv\Scripts\python.exe -m doc_translator.cli status --out .\translated
.\.venv\Scripts\python.exe -m doc_translator.cli logs --out .\translated --tail 50
.\.venv\Scripts\python.exe -m doc_translator.cli resume --out .\translated --job-id <job_id>
```

## Processing Model

1. Preflight checks document type, page count, extracted text, scanned-PDF detection, and estimated shards.
2. Segmenter creates stable text segments with IDs and layout metadata.
3. Batch queue groups segments by character/count limits.
4. Provider translates batches as JSON keyed by `segment_id` for LLM providers, or directly through NLLB for `offline_mt`.
5. Composer writes `.es.pdf` or `.es.docx`; PDF reflow may add continuation pages.
6. QA checks page policy, Unicode, repetition, typography, zip validity, and writes `*.qa.json`.

Large PDFs are processed as jobs with manifests and per-segment state. A 10,000-page book is not sent to the model as one payload; it is divided into pages, segments, batches, and shards.

Every job now writes a live monitor into SQLite:

- `job_progress`: current phase, percentage, segments/batches done and remaining, ETA, retries, and last error.
- `job_events`: timeline of phase changes, batch starts/completions, provider attempts, failures, retries, and QA.
- `batches` and `provider_attempts`: retryable batch state and provider call history.

The desktop UI reads this monitor every second, so it keeps showing where the job is, what remains, and whether a retry or error happened.

## Tests

```powershell
.\scripts\run_tests.ps1
```

The tests generate temporary PDF/DOCX fixtures and verify batching, provider parsing, cache reuse, NLLB tokenization, translation quality gates, DOCX package validity, fixed/reflow PDF behavior, continuation pages, scanned PDF detection, and end-to-end fake-provider translation.
