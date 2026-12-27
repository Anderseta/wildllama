# Stage an unmodified Inkling companion for devices older than CUDA 13 supports.
# Keep the primary inkling2 release intact. Only the CUDA runtime DLLs are shared.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceDir,
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$StageDir,
    [ValidateRange(1,128)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$tag = 'b12728'
$revision = 'ea722948146befb23c9529c1ec7f59fb2f34911f'
$dest = Join-Path $StageDir 'lib/ollama/inkling2/cuda_v12'
if (!$env:WILDLLAMA_CMAKE -or !$env:WILDLLAMA_NINJA -or !$env:WILDLLAMA_CUDA_ARCHITECTURES) {
    throw 'Load scripts/enter-windows-build-env.ps1 -Mode Native and select CUDA 12 first.'
}
if (Test-Path -LiteralPath $dest) { throw 'Choose an empty staging destination.' }
if (!(Test-Path -LiteralPath $SourceDir)) {
    & git -c core.autocrlf=false clone --branch $tag --depth 1 --single-branch https://github.com/ggml-org/llama.cpp.git $SourceDir
    if ($LASTEXITCODE) { throw 'Cannot retrieve llama.cpp.' }
}
function Assert-InklingSource {
    $head = & git -C $SourceDir rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $revision) { throw "Expected llama.cpp $tag ($revision)." }
    $diff = & git -C $SourceDir status --porcelain --untracked-files=normal
    if ($LASTEXITCODE -or $diff) { throw 'Use a clean Inkling checkout and a separate build directory.' }
}
Assert-InklingSource
& $env:WILDLLAMA_CMAKE -G Ninja -S $SourceDir -B $BuildDir @(
    "-DCMAKE_MAKE_PROGRAM=$env:WILDLLAMA_NINJA", '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_CUDA_ARCHITECTURES=$env:WILDLLAMA_CUDA_ARCHITECTURES",
    '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_CUDA=ON',
    '-DGGML_NATIVE=OFF', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_BMI2=ON',
    '-DGGML_CUDA_GRAPHS=ON', '-DGGML_CUDA_FA=ON', '-DLLAMA_BUILD_NUMBER=12728',
    '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_SERVER=ON',
    '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_OPENSSL=OFF'
)
if ($LASTEXITCODE) { throw 'Inkling CMake configuration failed.' }
$compiler = @(Get-ChildItem -Path "$BuildDir/CMakeFiles/*/CMakeCUDACompiler.cmake" -File)
if ($compiler.Count -ne 1 -or
    (Get-Content -LiteralPath $compiler[0].FullName -Raw) -notmatch '(?m)^set\(CMAKE_CUDA_COMPILER_TOOLKIT_VERSION "12\.') {
    throw 'The Inkling companion requires a CUDA 12 build tree.'
}
& $env:WILDLLAMA_CMAKE --build $BuildDir --target llama-server --parallel $Jobs
if ($LASTEXITCODE) { throw 'Inkling native build failed.' }
Assert-InklingSource
$receipt = [ordered]@{release=$tag; revision=$revision; cuda_major=12
    cuda_architectures=$env:WILDLLAMA_CUDA_ARCHITECTURES; files=[ordered]@{}}
[void][IO.Directory]::CreateDirectory($dest)
foreach ($file in @('ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll','ggml.dll','llama.dll','mtmd.dll',
                    'llama-common.dll','llama-server-impl.dll','llama-server.exe')) {
    Copy-Item -LiteralPath (Join-Path $BuildDir "bin/$file") -Destination $dest
}
Copy-Item -LiteralPath (Join-Path $SourceDir 'LICENSE') -Destination $dest
foreach ($file in (Get-ChildItem -LiteralPath $dest -File | Sort-Object Name)) {
    $receipt.files[$file.Name] = (Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant()
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dest 'engine.json') -Encoding UTF8
Write-Output "Staged $tag for Inkling 2 at $dest"
