param(
  [string]$Model = "facebook/nllb-200-distilled-600M",
  [string]$OutputDir = "models/nllb-200-distilled-600M-ct2",
  [string]$Quantization = "int8"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
  $Python = "python"
}

Push-Location $ProjectRoot
try {
  & $Python -m pip install -r requirements-offline.txt

  $OutputPath = Join-Path $ProjectRoot $OutputDir

  $Converter = Join-Path $ProjectRoot ".venv\Scripts\ct2-transformers-converter.exe"
  if (-not (Test-Path $Converter)) {
    $Converter = "ct2-transformers-converter"
  }

  & $Converter `
    --model $Model `
    --output_dir $OutputPath `
    --quantization $Quantization `
    --force `
    --copy_files tokenizer.json sentencepiece.bpe.model special_tokens_map.json tokenizer_config.json

  if ($LASTEXITCODE -ne 0) {
    throw "ct2-transformers-converter failed with exit code $LASTEXITCODE"
  }

  Write-Host "Offline model ready: $OutputPath"
}
finally {
  Pop-Location
}
