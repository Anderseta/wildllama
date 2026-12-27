# Build the optional NemoChonk and Muse Glimmer runner into an isolated *staging* tree.
# Use a dedicated source directory. Existing changes must match our patch exactly.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceDir,
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$StageDir,
    [ValidateRange(1,128)][int]$Jobs = 4,
    [switch]$TestCuda,
    [switch]$SideBySide
)

$ErrorActionPreference = 'Stop'
$tag = 'b13558'
$revision = 'f8437be4f0ae6876793ad85440acee0e4cdc2bf0'
$repo = Split-Path -Parent $PSScriptRoot
$patch = Join-Path $repo 'llama/nemochonk/runtime.patch'
$resources = Join-Path $repo 'llm/nemochonk'
if (!$env:WILDLLAMA_CMAKE -or !$env:WILDLLAMA_NINJA -or !$env:WILDLLAMA_CUDA_ARCHITECTURES) {
    throw 'Load scripts/enter-windows-build-env.ps1 -Mode Native in this shell first.'
}
if (!(Test-Path -LiteralPath $SourceDir)) {
    & git clone --branch $tag --depth 1 --single-branch https://github.com/ggml-org/llama.cpp.git $SourceDir
    if ($LASTEXITCODE) { throw 'Cannot retrieve llama.cpp.' }
}
$head = & git -C $SourceDir rev-parse HEAD
if ($LASTEXITCODE -or $head -ne $revision) { throw "Expected llama.cpp $tag ($revision)." }
$extra = & git -C $SourceDir ls-files --others --exclude-standard
if ($LASTEXITCODE -or $extra) { throw 'Use a dedicated source tree without untracked files.' }
& git -C $SourceDir diff --cached --quiet
if ($LASTEXITCODE) { throw 'Use a dedicated source tree without staged changes.' }
& git -C $SourceDir diff --quiet
if (!$LASTEXITCODE) {
    & git -C $SourceDir apply --check $patch
    if ($LASTEXITCODE) { throw 'Cannot apply NemoChonk patch.' }
    & git -C $SourceDir apply $patch
    if ($LASTEXITCODE) { throw 'Patch failed.' }
}
$diff = Join-Path $BuildDir 'native-source.patch'
New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
& git -C $SourceDir -c core.abbrev=12 diff --no-ext-diff --no-color --output=$diff
if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $diff).Hash -ne (Get-FileHash -LiteralPath $patch).Hash) {
    throw 'Source changes do not match the reviewed patch.'
}
& $env:WILDLLAMA_CMAKE -G Ninja -S $SourceDir -B $BuildDir @(
    "-DCMAKE_MAKE_PROGRAM=$env:WILDLLAMA_NINJA", '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_CUDA_ARCHITECTURES=$env:WILDLLAMA_CUDA_ARCHITECTURES",
    '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_CUDA=ON',
    '-DGGML_NATIVE=OFF', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_BMI2=ON',
    '-DGGML_CUDA_GRAPHS=ON', '-DGGML_CUDA_FA=ON', '-DLLAMA_BUILD_NUMBER=13558',
    '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_SERVER=ON',
    '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_OPENSSL=OFF'
)
if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
# The toolkit that actually compiled this tree determines the runtime DLLs.
# Never label a reused CMake tree using a different nvcc from the current PATH.
$compiler = @(Get-ChildItem -Path "$BuildDir/CMakeFiles/*/CMakeCUDACompiler.cmake" -File)
if ($compiler.Count -ne 1 -or
    (Get-Content -LiteralPath $compiler[0].FullName -Raw) -notmatch '(?m)^set\(CMAKE_CUDA_COMPILER_TOOLKIT_VERSION "(\d+)\.') {
    throw 'Cannot determine the CUDA toolkit version. Use a fresh CMake build directory.'
}
$cudaMajor = [int]$Matches[1]
if ($SideBySide -and $cudaMajor -ne 12) { throw 'The side-by-side companion requires CUDA 12.' }
$dest = Join-Path $StageDir 'lib/ollama/nemochonk'
if ($SideBySide) { $dest = Join-Path $dest "cuda_v$cudaMajor" }
if (Test-Path -LiteralPath $dest) { throw 'Choose an empty staging destination.' }
& $env:WILDLLAMA_CMAKE --build $BuildDir --target llama-server --parallel $Jobs
if ($LASTEXITCODE) { throw 'Native build failed.' }

# The two runs use separate processes because GGML reads this switch once.
$check = Join-Path $BuildDir 'bin/test-nemochonk.exe'
$test = Join-Path $repo 'llama/nemochonk/test-mxfp4.cpp'
$ggml = Join-Path $BuildDir 'ggml/src'
& $env:WILDLLAMA_CL /nologo /O2 /EHsc /std:c++17 /MD "/I$SourceDir/ggml/include" $test `
    "/Fo$BuildDir/test-nemochonk.obj" "/Fe:$check" /link "/libpath:$ggml" ggml-cpu.lib ggml-base.lib ggml.lib
if ($LASTEXITCODE) { throw 'Cannot build NemoChonk CPU verification.' }
$old = $env:GGML_CPU_DISABLE_FUSION
try {
    $dump = Join-Path $BuildDir 'test-nemochonk.bin'
    $env:GGML_CPU_DISABLE_FUSION = '1'
    & $check $dump
    if ($LASTEXITCODE) { throw 'Reference MoE test failed.' }
    $reference = (Get-FileHash -LiteralPath $dump).Hash
    $env:GGML_CPU_DISABLE_FUSION = '0'
    & $check $dump
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $dump).Hash -ne $reference) {
        throw 'Fused CPU expert results differ from reference.'
    }
    Write-Output "Verified MXFP4 split expert outputs ($reference)"
} finally {
    $env:GGML_CPU_DISABLE_FUSION = $old
}

$sampling = Join-Path $BuildDir 'bin/test-nemochonk-sampling.exe'
$source = Join-Path $repo 'llama/nemochonk/test-sampling.cpp'
& $env:WILDLLAMA_CL /nologo /O2 /EHsc /std:c++17 /MD "/I$SourceDir/include" "/I$SourceDir/ggml/include" $source `
    "/Fo$BuildDir/test-nemochonk-sampling.obj" "/Fe:$sampling" /link "/libpath:$BuildDir/src" llama.lib
if ($LASTEXITCODE) { throw 'Cannot compile the native sampler test.' }
& $sampling
if ($LASTEXITCODE) { throw "NemoChonk sampling changed (case $LASTEXITCODE)." }

$lookup = Join-Path $BuildDir 'bin/test-muse.exe'
$source = Join-Path $repo 'llama/nemochonk/test-muse.cpp'
& $env:WILDLLAMA_CL /nologo /O2 /EHsc /std:c++17 /MD "/I$SourceDir/include" "/I$SourceDir/common" `
    "/I$SourceDir/ggml/include" "/I$SourceDir/ggml/src" $source "/Fo$BuildDir/test-muse.obj" "/Fe:$lookup" `
    /link "/libpath:$BuildDir/common" llama-common.lib
if ($LASTEXITCODE) { throw 'Cannot compile the Muse test.' }
& $lookup
if ($LASTEXITCODE) { throw "Muse lookup, DFlash-2 or IQ3_S sign test failed (case $LASTEXITCODE)." }

$hostCheck = Join-Path $BuildDir 'bin/test-muse-host.exe'
$source = Join-Path $repo 'llama/nemochonk/test-muse-host.cpp'
& $env:WILDLLAMA_CL /nologo /O2 /EHsc /std:c++17 /MD /DNDEBUG `
    "/I$SourceDir/include" "/I$SourceDir/common" "/I$SourceDir/src" "/I$SourceDir/ggml/include" `
    "/I$SourceDir/ggml/src" $source "/Fo$BuildDir/test-muse-host.obj" "/Fe:$hostCheck" `
    /link "/libpath:$ggml" ggml-base.lib
if ($LASTEXITCODE) { throw 'Cannot compile the Muse host tests.' }
& $hostCheck
if ($LASTEXITCODE) { throw "Muse attention mask, logits or draft history failed (case $LASTEXITCODE)." }

if ($TestCuda) {
    $test = Join-Path $BuildDir 'bin/test-muse-cuda.exe'
    $source = Join-Path $repo 'llama/nemochonk/test-muse-cuda.cpp'
    & $env:WILDLLAMA_CL /nologo /O2 /EHsc /std:c++17 /MD "/I$SourceDir/ggml/include" $source `
        "/Fo$BuildDir/test-muse-cuda.obj" "/Fe:$test" /link "/libpath:$ggml" ggml-base.lib ggml.lib
    if ($LASTEXITCODE) { throw 'Cannot build Muse CUDA verification.' }
    & $test (Join-Path $BuildDir 'bin/ggml-cuda.dll')
    if ($LASTEXITCODE) { throw "Muse CUDA shortlist failed (case $LASTEXITCODE)." }
}

New-Item -ItemType Directory -Path $dest -Force | Out-Null
$receipt = [ordered]@{release=$tag; revision=$head; patch_sha256=(Get-FileHash -LiteralPath $patch).Hash.ToLowerInvariant()
    cuda_major=$cudaMajor; cuda_architectures=$env:WILDLLAMA_CUDA_ARCHITECTURES; files=[ordered]@{}
    environment=@('LLAMA_ARG_MOE_CACHE_CPU_SHARE','WILDLLAMA_NEMO_THREADS','WILDLLAMA_NEMO_LOOKUP','WILDLLAMA_MUSE_TOPK','WILDLLAMA_MUSE_GRID',
        'WILDLLAMA_MUSE_DRAFT_RESERVED','LLAMA_ARG_CTX_CHECKPOINTS','LLAMA_ARG_SPEC_DRAFT_SAMPLING',
        'WILDLLAMA_MUSE_TREE','WILDLLAMA_MUSE_PACK','WILDLLAMA_MUSE_BLOCKING','OMP_WAIT_POLICY')}
foreach ($file in @('ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll','ggml.dll','llama.dll','mtmd.dll',
                    'llama-common.dll','llama-server-impl.dll','llama-server.exe')) {
    Copy-Item -LiteralPath (Join-Path $BuildDir "bin/$file") -Destination $dest
}
foreach ($file in @('mistralai-NemoChonk.jinja','LICENSE')) {
    Copy-Item -LiteralPath (Join-Path $resources $file) -Destination $dest
}
Copy-Item -LiteralPath (Join-Path $repo 'llama/nemochonk/LICENSE.glimmer-turbo') -Destination $dest
foreach ($file in (Get-ChildItem -LiteralPath $dest -File | Sort-Object Name)) {
    $receipt.files[$file.Name] = (Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant()
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dest 'engine.json') -Encoding UTF8
Write-Output "Staged $tag for NemoChonk and Muse Glimmer at $dest"
