param(
    [Parameter(Mandatory)][string]$WildllamaRoot,
    [string]$ModelsDir = $env:OLLAMA_MODELS,
    [switch]$SkipModels
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath($WildllamaRoot)
if (!$ModelsDir) { $ModelsDir = Join-Path $root 'models' }
$py = Join-Path $root 'runtime/narration/tts/Scripts/python.exe'
if (!(Test-Path -LiteralPath $py)) { throw 'Prepare primeiro o Python 3.12 integrado de narração (tts).' }
& $py -I -B -c "import sys, torch, PIL, numpy, scipy, onnxruntime, safetensors; assert sys.version_info[:2] == (3, 12) and torch.version.cuda"
if ($LASTEXITCODE) { throw 'Ambiente CUDA do Python integrado incompatível.' }
$source = Join-Path (Split-Path $PSScriptRoot -Parent) 'mesh'
$lib = Join-Path $root 'lib/mesh'
$runtime = Join-Path $root 'runtime/mesh'
[void][IO.Directory]::CreateDirectory($lib)
[void][IO.Directory]::CreateDirectory($runtime)
foreach ($file in 'worker.py','flito.py','prepare.py','formats.py','geometry.py','decoders.py','install.py','catalog.json','LICENSE_MODEL','NOTICE.md') {
    $original = Join-Path $source $file
    $target = Join-Path $lib $file
    Copy-Item -LiteralPath $original -Destination $target -Force
    if ((Get-FileHash -LiteralPath $original).Hash -ne (Get-FileHash -LiteralPath $target).Hash) { throw "Falha ao instalar $file" }
}
& $py -I -B -u (Join-Path $lib 'install.py') runtime $runtime
if ($LASTEXITCODE) { throw 'Falha ao preparar o runtime de malhas.' }
if (!$SkipModels) {
    & $py -I -B -u (Join-Path $lib 'install.py') models (Join-Path $ModelsDir '3d')
    if ($LASTEXITCODE) { throw 'Falha ao instalar os pesos 3D.' }
}
