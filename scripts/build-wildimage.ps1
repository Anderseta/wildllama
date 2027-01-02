#Requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$SourceDirectory,
    [Parameter(Mandatory = $true)][string]$BaseRuntimeDirectory,
    [Parameter(Mandatory = $true)][string]$BuildDirectory,
    [Parameter(Mandatory = $true)][string]$Destination,
    [string]$VisualStudioDirectory = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
    [ValidatePattern('^\d+\.\d+\.\d+$')][string]$MsvcVersion = '14.39.33519',
    [string]$CmakePath = 'C:\Python310\Lib\site-packages\cmake\data\bin\cmake.exe',
    [string]$CudaDirectory = '',
    [string]$CudaBackendPath,
    [string]$MiniMaxAttentionPython,
    [string]$CudaArchitectures = '80;89;120',
    [ValidateRange(1, 16)][int]$Parallel = 2,
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot 'cuda-toolkit.ps1')
$repository = Split-Path -Parent $PSScriptRoot
$sourceRevision = 'b9d7176bf88fe465576e0aafbe47ba253ffcfc2c'
$runtimeRevision = 'b9d7176-wildllama-h3-93'
$originalOutputEncoding = [Console]::OutputEncoding
$originalEnvironment = @{}
Get-ChildItem Env: | ForEach-Object { $originalEnvironment[$_.Name] = $_.Value }

function Assert-DataPath([string]$Value) {
    if (-not [IO.Path]::IsPathFullyQualified($Value)) { throw "Use an absolute data path: $Value" }
    $absolute = [IO.Path]::GetFullPath($Value).TrimEnd('\', '/')
    if ($absolute -eq [IO.Path]::GetPathRoot($Value).TrimEnd('\', '/')) { throw 'Choose a dedicated data directory, not a drive root.' }
    if ([IO.Path]::GetPathRoot($absolute) -ieq 'C:\') { throw "Build inputs and outputs must be outside C: $absolute" }
    $ancestor = $absolute
    while ($ancestor) {
        if (Test-Path -LiteralPath $ancestor) {
            $item = Get-Item -LiteralPath $ancestor -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                $resolved = $item.ResolveLinkTarget($true)
                if (-not $resolved -or [IO.Path]::GetPathRoot($resolved.FullName) -ieq 'C:\') {
                    throw "Data path resolves through an unsafe link: $ancestor"
                }
            }
        }
        $parent = Split-Path -Parent $ancestor
        if (-not $parent -or $parent -eq $ancestor) { break }
        $ancestor = $parent
    }
    return $absolute
}

function Assert-Tool([string]$Value) {
    if (-not (Test-Path -LiteralPath $Value -PathType Leaf)) { throw "Required existing tool not found: $Value" }
    return $Value
}

# Later overlays may change the context of earlier ones. Verify those earlier
# patches on private copies without reversing edits in the user's source tree.
function Test-OverlaidPatch([string[]]$Patches, [switch]$RequireAll) {
    if ($Patches.Count -lt 2) { return $false }
    $probe = Join-Path $temporaryDirectory ([guid]::NewGuid().ToString('N'))
    $null = New-Item -ItemType Directory -Path $probe
    try {
        & git -C $probe init --quiet
        if ($LASTEXITCODE) { return $false }
        $stats = @(& git -C $SourceDirectory apply --numstat @Patches)
        if ($LASTEXITCODE) { return $false }
        foreach ($line in $stats) {
            $name = ($line -split "`t", 3)[2]
            if (-not $name -or $name -notmatch '^[\w./-]+$' -or $name -match '(^/|(^|/)\.\.(/|$))') { return $false }
            $source = Join-Path $SourceDirectory $name
            $copy = Join-Path $probe $name
            if ((Test-Path -LiteralPath $source -PathType Leaf) -and !(Test-Path -LiteralPath $copy)) {
                $null = [IO.Directory]::CreateDirectory((Split-Path -Parent $copy))
                [IO.File]::Copy($source, $copy)
            }
        }
        for ($i = $Patches.Count - 1; $i -gt 0; $i--) {
            # git apply is atomic for each patch. Reversing on the private
            # copy can double as the availability test for partial stacks.
            & git -C $probe apply --reverse $Patches[$i] 2>$null
            if ($RequireAll -and $LASTEXITCODE) { return $false }
        }
        & git -C $probe apply --reverse --check $Patches[0] 2>$null
        return $LASTEXITCODE -eq 0
    } finally {
        if ((Resolve-Path -LiteralPath $probe).Path -eq $probe -and (Split-Path -Parent $probe) -eq $temporaryDirectory) {
            [IO.Directory]::Delete($probe, $true)
        }
    }
}

# A validated CuTe build exports a device-only kernel. No Python, Torch or
# JIT cache is needed at inference. Keep the cuDNN DLLs local to WildImage.
function Prepare-H3Attention([string]$Python) {
    $pythonPath = Assert-Tool (Assert-DataPath $Python)
    $sdk = Join-Path $BuildDirectory 'h3-sdpa'
    New-Item -ItemType Directory -Force -Path $sdk | Out-Null
    $generator = Join-Path $repository 'scripts/build-minimax-fa4.py'
    $files = @()
    $site = (& $pythonPath -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))').Trim()
    if ($LASTEXITCODE -or !$site) {throw 'Cannot locate the MiniMax compiler packages.'}
    $site = Assert-DataPath $site
    $cuDNN = Join-Path $site 'nvidia/cudnn'
    if (!(Test-Path -LiteralPath (Join-Path $site 'nvidia_cudnn_cu13-9.29.0.40.dist-info'))) {
        throw 'Install the pinned cuDNN package from the MiniMax build requirements.'
    }
    Get-ChildItem -LiteralPath (Join-Path $cuDNN 'include') -Filter '*.h' -File | ForEach-Object {
        Copy-ReplacingFile $_.FullName (Join-Path $sdk $_.Name)
    }
    Invoke-Checked $pythonPath @('-I', $generator, (Join-Path $sdk 'wildimage_fa4.inc')) (Join-Path $sdk 'export.log') | Out-Null
    $files += @{source=(Join-Path $site 'flash_attn_4-4.0.0b44.dist-info/licenses/LICENSE');name='FlashAttention-LICENSE.txt'}
    $files += @{source=(Join-Path $site 'flash_attn_4-4.0.0b44.dist-info/licenses/AUTHORS');name='FlashAttention-AUTHORS.txt'}
    $files += @{source=(Join-Path $site 'quack_kernels-0.6.5.dist-info/licenses/LICENSE');name='QuACK-LICENSE.txt'}
    $files += @{source=(Join-Path $site 'nvidia_cudnn_cu13-9.29.0.40.dist-info/licenses/LICENSE');name='cuDNN-LICENSE.txt'}
    # The SDPA backend loads the graph API directly. Its heuristics can
    # reference tensor IR even when the selected engine is precompiled.
    foreach ($name in @('cudnn_graph', 'cudnn_heuristic', 'cudnn_engines_precompiled', 'cudnn_engines_runtime_compiled', 'cudnn_engines_tensor_ir')) {
        $dll = $name + '64_9.dll'
        $files += @{source=(Assert-Tool (Join-Path $cuDNN "bin/$dll"));name=$dll}
    }
    return @{directory=$sdk; files=$files}
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$Log) {
    $output = @(& $Executable @Arguments 2>&1 | Tee-Object -FilePath $Log)
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        $output | Select-Object -Last 30 | Write-Host
        throw "Command failed ($code): $Executable; log: $Log"
    }
    return $output
}

function Copy-ReplacingFile([string]$Source, [string]$Target) {
    $Target = Assert-DataPath $Target
    if (Test-Path -LiteralPath $Target -PathType Leaf) {
        $existing = Get-Item -LiteralPath $Target -Force
        # Keep timestamps on identical regular files: touching copied headers
        # otherwise invalidates every dependent native compilation unit.
        if (-not ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            $inputFile = Get-Item -LiteralPath $Source -Force
            if ($existing.Length -eq $inputFile.Length -and
                (Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash -eq
                (Get-FileHash -LiteralPath $Source -Algorithm SHA256).Hash) {
                return
            }
        }
    }
    $directory = Split-Path -Parent $Target
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    $temporary = Join-Path $directory ('.' + [IO.Path]::GetFileName($Target) + '.' + [guid]::NewGuid().ToString('N') + '.tmp')
    try {
        Copy-Item -LiteralPath $Source -Destination $temporary
        # A replacement may have been authored before the previous build.
        # Ninja compares mtimes; give changed bytes a fresh publication time.
        [IO.File]::SetLastWriteTimeUtc($temporary, [DateTime]::UtcNow)
        # Unlink the old directory entry first: an old hard link must never cause
        # replacement bytes to be written into the released runtime's file.
        if (Test-Path -LiteralPath $Target) { Remove-Item -LiteralPath $Target -Force }
        Move-Item -LiteralPath $temporary -Destination $Target
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    }
}

function File-Record([string]$Path, [string]$Name) {
    $item = Get-Item -LiteralPath $Path
    return @{ name = $Name; size = $item.Length; sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
}

try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $SourceDirectory = Assert-DataPath $SourceDirectory
    $BaseRuntimeDirectory = Assert-DataPath $BaseRuntimeDirectory
    $BuildDirectory = Assert-DataPath $BuildDirectory
    $Destination = Assert-DataPath $Destination
    foreach ($output in @($Destination, $BuildDirectory)) {
        if ($output -ieq $BaseRuntimeDirectory -or $output.StartsWith($BaseRuntimeDirectory + '\', [StringComparison]::OrdinalIgnoreCase) -or $BaseRuntimeDirectory.StartsWith($output + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Build and destination directories must not overlap the released base runtime.'
        }
    }
    if ($BuildDirectory -ieq $SourceDirectory -or $BuildDirectory -ieq $Destination -or $Destination -ieq $SourceDirectory) {
        throw 'Use separate source, build and destination directories.'
    }
    $useBuildEnvironment = $env:WILDLLAMA_BUILD_MODE -eq 'Native' -and
        -not $PSBoundParameters.ContainsKey('VisualStudioDirectory') -and -not $PSBoundParameters.ContainsKey('MsvcVersion')
    if ($useBuildEnvironment) {
        $toolDirectory = Split-Path -Parent (Assert-Tool $env:CC)
        $MsvcVersion = $env:VCToolsVersion
        $ninja = Assert-Tool $env:WILDLLAMA_NINJA
        if (-not $PSBoundParameters.ContainsKey('CmakePath')) { $CmakePath = $env:WILDLLAMA_CMAKE }
    } else {
        $toolDirectory = Join-Path $VisualStudioDirectory "VC/Tools/MSVC/$MsvcVersion/bin/Hostx64/x64"
        $vcvars = Assert-Tool (Join-Path $VisualStudioDirectory 'VC/Auxiliary/Build/vcvars64.bat')
        $ninja = Assert-Tool (Join-Path $VisualStudioDirectory 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe')
    }
    $cl = Assert-Tool (Join-Path $toolDirectory 'cl.exe')
    $lib = Assert-Tool (Join-Path $toolDirectory 'lib.exe')
    $dumpbin = Assert-Tool (Join-Path $toolDirectory 'dumpbin.exe')
    $CmakePath = Assert-Tool $CmakePath
    $CudaDirectory = Find-WildLlamaCudaToolkit -Directory $CudaDirectory
    $nvcc = Assert-Tool (Join-Path $CudaDirectory 'bin/nvcc.exe')
    $cudaVersionOutput = (& $nvcc --version | Out-String)
    if ($LASTEXITCODE -ne 0 -or $cudaVersionOutput -notmatch 'release (12|13)\.\d+, V([0-9.]+)') { throw 'Unsupported CUDA compiler.' }
    $cudaMajor = $Matches[1]
    $cudaVersion = $Matches[2]
    if (-not $PrepareOnly -and $cudaMajor -ne '12' -and -not $CudaBackendPath) {
        throw 'Supply -CudaBackendPath with the pinned image GGML CUDA backend rebuilt for this toolkit.'
    }
    if ($CudaBackendPath) { $CudaBackendPath = Assert-Tool (Assert-DataPath $CudaBackendPath) }
    $temporaryDirectory = Join-Path $BuildDirectory 'temp'
    $imports = Join-Path $BuildDirectory 'imports'
    $probeDirectory = Join-Path $BuildDirectory 'abi-probe'
    $cmakeDirectory = Join-Path $BuildDirectory 'cmake'
    New-Item -ItemType Directory -Force -Path $BuildDirectory, $temporaryDirectory, $imports, $probeDirectory | Out-Null
    $env:TEMP = $temporaryDirectory
    $env:TMP = $temporaryDirectory
    $env:VSCMD_SKIP_SENDTELEMETRY = '1'
    # Ninja must recognize /showIncludes to track header dependencies. Localized
    # MSVC output can be decoded with the wrong code page during CMake probing.
    $env:VSLANG = '1033'

    if (-not $useBuildEnvironment) {
        $toolsetVersion = (($MsvcVersion -split '\.')[0..1] -join '.')
        $environmentLines = & $env:ComSpec /d /s /c ('call "' + $vcvars + '" -vcvars_ver=' + $toolsetVersion + ' >nul && set')
        if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the requested MSVC environment.' }
        foreach ($line in $environmentLines) {
            if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
        }
    } elseif (-not $env:INCLUDE -or -not $env:LIB -or -not $MsvcVersion) {
        throw 'Initialize the Native build environment before building WildImage.'
    }
    if ($env:VCToolsVersion -ne $MsvcVersion) { throw "Unexpected initialized MSVC version: $env:VCToolsVersion" }
    foreach ($name in @('CL', '_CL_', 'CFLAGS', 'CXXFLAGS', 'CUDAFLAGS', 'LDFLAGS')) { [Environment]::SetEnvironmentVariable($name, $null, 'Process') }
    $env:TEMP = $temporaryDirectory
    $env:TMP = $temporaryDirectory
    $env:CUDA_CACHE_PATH = Join-Path $BuildDirectory 'cuda-cache'
    $env:CUDA_VISIBLE_DEVICES = '-1'
    # The preset shell can point at the primary toolkit. CMake's CUDA
    # compiler probe consults these before its cache, even with -D flags.
    $env:CUDACXX = $nvcc
    $env:CUDAHOSTCXX = $cl
    $env:CUDA_PATH = $CudaDirectory
    $env:CUDA_HOME = $CudaDirectory
    $env:VSLANG = '1033'
    $env:VSCMD_SKIP_SENDTELEMETRY = '1'
    $env:PATH = "$toolDirectory;$(Split-Path -Parent $ninja);$CudaDirectory\bin;$CudaDirectory\bin\x64;$BaseRuntimeDirectory;$env:PATH"
    New-Item -ItemType Directory -Force -Path $env:CUDA_CACHE_PATH | Out-Null
    if ($CudaBackendPath) {
        $dependencies = Invoke-Checked $dumpbin @('/nologo', '/dependents', $CudaBackendPath) (Join-Path $BuildDirectory 'cuda-backend-dependencies.log')
        # nvcc can link cudart statically; cuBLAS identifies the toolkit family.
        $vendorDependencies = @($dependencies | Where-Object { $_ -match '^\s*(cudart|cublas|cublasLt)64_\d+\.dll\s*$' })
        if (-not ($vendorDependencies -match "^\s*cublas64_$cudaMajor\.dll\s*$") -or
            ($vendorDependencies -notmatch "64_$cudaMajor\.dll\s*$")) {
            throw "The rebuilt image backend must link the CUDA $cudaMajor runtime."
        }
    }

    $actualRevision = (& git -C $SourceDirectory rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $actualRevision -ne $sourceRevision) { throw "Unexpected stable-diffusion.cpp revision: $actualRevision" }
    $submodules = @{}
    foreach ($relative in @('ggml', 'thirdparty/cutlass', 'thirdparty/libwebp', 'thirdparty/libwebm')) {
        $treeEntry = (& git -C $SourceDirectory ls-tree HEAD $relative) -join ''
        if ($LASTEXITCODE -ne 0 -or $treeEntry -notmatch '^160000 commit ([0-9a-f]{40})\s') { throw "Missing pinned submodule: $relative" }
        $expectedRevision = $Matches[1]
        $actual = (& git -C (Join-Path $SourceDirectory $relative) rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $actual -ne $expectedRevision) { throw "Unexpected submodule revision: $relative" }
        & git -C (Join-Path $SourceDirectory $relative) diff --quiet HEAD
        if ($LASTEXITCODE -ne 0) { throw "Submodule contains modified tracked inputs: $relative" }
        $submodules[$relative] = $actual
    }
    $ggmlRevision = $submodules['ggml']
    if (-not $ggmlRevision.StartsWith('d803c238')) { throw "Unexpected patched GGML revision: $ggmlRevision" }
    $baseManifestPath = Join-Path $BaseRuntimeDirectory 'wildimage-runtime.json'
    $baseManifest = Get-Content -LiteralPath $baseManifestPath -Raw | ConvertFrom-Json
    if ($baseManifest.revision -ne $sourceRevision) { throw 'Base runtime is not the pinned upstream release.' }
    $baseFiles = @{}
    foreach ($entry in $baseManifest.files) {
        if ([IO.Path]::GetFileName($entry.name) -ne $entry.name) { throw 'Base manifest contains a non-local filename.' }
        $record = File-Record (Join-Path $BaseRuntimeDirectory $entry.name) $entry.name
        if ($record.sha256 -ne $entry.sha256 -or $record.size -ne $entry.size) { throw "Base runtime file differs from its manifest: $($entry.name)" }
        $baseFiles[$entry.name] = $record
    }
    $importedFiles = @()
    foreach ($stem in @('ggml', 'ggml-base', 'ggml-cpu-x64', 'ggml-cuda')) {
        $dll = Join-Path $BaseRuntimeDirectory "$stem.dll"
        $record = $baseFiles["$stem.dll"]
        if (-not $record) { throw "Base runtime DLL is not recorded: $stem.dll" }
        $exports = Invoke-Checked $dumpbin @('/nologo', '/exports', $dll) (Join-Path $imports "$stem.exports.txt")
        $symbols = @($exports | ForEach-Object { if ($_ -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)') { $Matches[1] } })
        if (-not $symbols.Count) { throw "No exports found in $dll" }
        $definition = Join-Path $imports "$stem.def"
        @("LIBRARY $stem.dll", 'EXPORTS') + $symbols | Set-Content -LiteralPath $definition -Encoding ascii
        Invoke-Checked $lib @('/nologo', '/machine:x64', "/def:$definition", "/out:$(Join-Path $imports "$stem.lib")") (Join-Path $imports "$stem.lib.log") | Out-Null
        $importedFiles += $record
    }

    $ggmlInclude = Join-Path $SourceDirectory 'ggml/include'
    $ggmlPrivate = Join-Path $SourceDirectory 'ggml/src'
    @'
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <string>
int main() {
    const size_t overhead = ggml_tensor_overhead();
    if (GGML_MAX_NAME != 160 || overhead != sizeof(ggml_tensor) + 32) {
        std::fprintf(stderr, "GGML ABI mismatch: header=%zu overhead=%zu name=%d\n", sizeof(ggml_tensor), overhead, GGML_MAX_NAME);
        return 11;
    }
    ggml_init_params params = { overhead + 1024, nullptr, false };
    ggml_context * context = ggml_init(params);
    if (!context) return 12;
    ggml_tensor * tensor = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1);
    const std::string name(130, 'n');
    ggml_set_name(tensor, name.c_str());
    const float value = 42.0f;
    std::memcpy(tensor->data, &value, sizeof(value));
    const bool valid = std::strcmp(ggml_get_name(tensor), name.c_str()) == 0 &&
        std::strcmp(tensor->name, name.c_str()) == 0 && *ggml_get_data_f32(tensor) == value;
    std::printf("GGML ABI: tensor=%zu overhead=%zu name=%zu CPU-value=%.1f %s\n", sizeof(ggml_tensor), overhead, std::strlen(tensor->name), *ggml_get_data_f32(tensor), valid ? "PASS" : "FAIL");
    ggml_free(context);
    return valid ? 0 : 13;
}
'@ | Set-Content -LiteralPath (Join-Path $probeDirectory 'abi-probe.cpp') -Encoding ascii
    Push-Location $probeDirectory
    try {
        Invoke-Checked $cl @('/nologo', '/std:c++17', '/EHsc', '/MD', '/DGGML_SHARED', '/DGGML_BACKEND_SHARED', '/DGGML_MAX_NAME=160', "/I$ggmlInclude", 'abi-probe.cpp', '/Fe:abi-probe.exe', '/Fo:abi-probe.obj', '/Fd:abi-probe.pdb', '/link', (Join-Path $imports 'ggml-base.lib')) (Join-Path $probeDirectory 'compile.log') | Out-Null
        Copy-ReplacingFile (Join-Path $BaseRuntimeDirectory 'ggml-base.dll') (Join-Path $probeDirectory 'ggml-base.dll')
        $probe = Invoke-Checked (Join-Path $probeDirectory 'abi-probe.exe') @() (Join-Path $probeDirectory 'result.log')
        $probe | Write-Host
    } finally { Pop-Location }

    $cmakeIncludes = @($ggmlInclude, $ggmlPrivate) | ForEach-Object { $_.Replace('\', '/') }
    $configuration = @('# Generated from the verified released DLL exports. No GGML compilation.', 'set(ggml_FOUND TRUE)', 'set(GGML_FOUND TRUE)')
    foreach ($pair in @(@('base', 'ggml-base'), @('cpu', 'ggml-cpu-x64'), @('cuda', 'ggml-cuda'), @('ggml', 'ggml'))) {
        $target = $pair[0]
        $stem = $pair[1]
        $configuration += @(
            "add_library(ggml::$target SHARED IMPORTED GLOBAL)",
            "set_target_properties(ggml::$target PROPERTIES",
            "  IMPORTED_LOCATION `"$((Join-Path $BaseRuntimeDirectory "$stem.dll").Replace('\', '/'))`"",
            "  IMPORTED_IMPLIB `"$((Join-Path $imports "$stem.lib").Replace('\', '/'))`"",
            "  INTERFACE_INCLUDE_DIRECTORIES `"$($cmakeIncludes -join ';')`"",
            '  INTERFACE_COMPILE_DEFINITIONS "GGML_SHARED;GGML_BACKEND_SHARED;GGML_MAX_NAME=160")'
        )
    }
    $configuration += 'set_property(TARGET ggml::ggml PROPERTY INTERFACE_LINK_LIBRARIES "ggml::base;ggml::cpu;ggml::cuda")'
    $configuration | Set-Content -LiteralPath (Join-Path $imports 'ggml-config.cmake') -Encoding utf8

    $nativeDirectory = Join-Path $repository 'third_party/wildimage/native'
    $conditioningDirectory = Join-Path $SourceDirectory 'src/conditioning'
    New-Item -ItemType Directory -Force -Path $conditioningDirectory | Out-Null
    $sourceInputs = @()
    $legacyOnly = $CudaArchitectures -match '^[56][0-9](-real|-virtual)?(;[56][0-9](-real|-virtual)?)*$'
    $legacyHeaders = @()
    foreach ($name in @('wildimage_conditioning_cache.h', 'wildimage_conditioning_store.h', 'wildimage_ram_budget.h')) {
        $header = Join-Path $nativeDirectory $name
        Copy-ReplacingFile $header (Join-Path $conditioningDirectory $name)
        $sourceInputs += File-Record $header "third_party/wildimage/native/$name"
    }
    Copy-ReplacingFile (Join-Path $nativeDirectory 'wildimage_ram_budget.h') (Join-Path $SourceDirectory 'src/core/wildimage_ram_budget.h')
    foreach ($name in @('wildimage_fp8.h', 'wildimage_scaled_projection.h', 'wildimage_flash_values.h', 'wildimage_fp8.cu', 'wildimage_cuda_wait.h','wildimage_edit_crop.h','wildimage_h3_frames.h', 'wildimage_h3_values.h', 'wildimage_h3_key.h', 'wildimage_h3_rope.h', 'wildimage_video_output.h', 'wildimage_h3_epilogue.h', 'wildimage_h3_epilogue.cuh', 'wildimage_h3_spatial.h', 'wildimage_h3_spatial.cuh', 'wildimage_h3_reference.h', 'wildimage_h3_decoder.h', 'wildimage_h3_decoder.cuh', 'wildimage_h3_residual.h', 'wildimage_h3_residual.cuh', 'wildimage_h3_decoder_flash.cuh', 'wildimage_h3_decoder_projection.cuh', 'wildimage_h3_decoder_mlp.cuh', 'wildimage_h3_w4.cuh', 'wildimage_h3_panels.h', 'wildimage_h3_rotation.cuh', 'wildimage_h3_tma.cuh', 'wildimage_h3_tensor_map.h', 'wildimage_h3_quantized.h', 'wildimage_h3_export.h', 'wildimage_h3_packets.h', 'wildimage_h3_border.h', 'wildimage_h3_border.cuh','wildimage_h3_conv.cuh', 'wildimage_h3_join.h', 'wildimage_h3_preview.h', 'wildimage_h3_io.h', 'wildimage_h3_audio.h', 'wildimage_h3_audio.cuh', 'wildimage_h3_ffn.cuh', 'wildimage_h3_attention.h', 'wildimage_h3_attention.cpp', 'wildimage_h3_sampling.h', 'wildimage_h3_qkv.h', 'wildimage_h3_qkv.cuh', 'wildimage_h3_rotary.h', 'wildimage_h3_rotary.cuh', 'wildimage_qwen_rows.h', 'wildimage_qwen_rows.cuh', 'wildimage_qwen_norm.h', 'wildimage_qwen_norm.cuh', 'wildimage_qwen_vae.h', 'wildimage_qwen_vae.cuh', 'wildimage_qwen_reference.h', 'wildimage_qwen_sampling.h')) {
        $header = Join-Path $nativeDirectory $name
        $target = if ($name.EndsWith('.cu')) { "src/core/cuda/$name" } else { "src/core/$name" }
        $prepared = $header
        if ($legacyOnly -and $name.EndsWith('.cuh')) {
            # CUDA grid-constant parameters require SM70. Keep the exact
            # by-value arguments and computations on earlier architectures.
            # Transform only generated private copies, never CUDA headers.
            $sourceText = [IO.File]::ReadAllText($header)
            if ($sourceText.Contains('const __grid_constant__ ')) {
                $prepared = Join-Path $temporaryDirectory $name
                [IO.File]::WriteAllText($prepared, $sourceText.Replace('const __grid_constant__ ', 'const '))
                $legacyHeaders += File-Record $prepared $target
            }
        }
        Copy-ReplacingFile $prepared (Join-Path $SourceDirectory $target)
        $sourceInputs += File-Record $header "third_party/wildimage/native/$name"
    }
    $patches = @('0001-conditioning-disk-cache.patch','0002-bounded-ram-offload.patch','0003-fp8-shared-packing.patch','0005-int8-workspaces.patch','0006-final-decode-staging.patch','0007-gguf-original-shapes.patch','0008-moss-edit.patch','0009-minimax-views-and-weight-io.patch','0010-lazy-graph-cut-planning.patch','0011-minimax-target-queries.patch','0012-minimax-default-target-queries.patch','0013-minimax-edits.patch','0014-wan-video-staging.patch','0015-stream-webm-output.patch','0016-wan-extended-umt5.patch','0017-openclip-vision-tower.patch','0018-wan-video-memory.patch','0019-wan-encode-blocks.patch','0020-wan-long-video-ffn.patch','0021-wan-video-work.patch','0022-wan-retry-reference.patch','0023-wan-long-attention.patch','0024-wan-host-tier.patch','0025-wan-wddm-weight-pages.patch','0026-wan-query-workspace.patch','0027-reclaim-idle-device-buffers.patch','0028-wan-step-resume.patch','0029-wan-reference-input.patch','0030-wan-decode-tile-work.patch','0031-t5-position-buckets.patch','0032-wan-cuda-borders-and-mask.patch','0033-wan-grid-and-modulation.patch','0034-wan-mapped-cuda-upload.patch','0035-wan-prompt-embedding-rows.patch','0036-wan-webm-packet-pipeline.patch','0037-wan-long-reference-and-layout.patch','0038-wan-diffusion-work.patch','0039-wan-pipeline.patch','0040-wan-sparse-reference.patch','0041-wan-direct-video-tiles.patch','0042-wan-vae-layout.patch','0043-wan-shared-conditioning.patch','0044-wan-reader-headroom.patch','0045-wan-sage-fp8.patch','0046-wan-diffusion-attention.patch','0047-wan-sage-diagnostics.patch','0048-wan-sage-direct-output.patch','0049-wan-file-read-ahead.patch','0050-wan-sage-value-layout.patch','0051-qwen-image-denoising.patch','0052-qwen-flash-prefix.patch','0053-qwen-scaled-projections.patch','0054-qwen-flash-values-and-lora.patch','0055-seeded-image-series.patch','0056-retain-series-decoder.patch','0057-stream-qwen-image-series.patch','0058-reuse-series-text-conditioning.patch','0059-fix-image-series-buffer-lifetime.patch','0060-release-image-work-between-seeds.patch','0061-wan-sage-i2v-packing.patch','0062-wan-sage-host-activations.patch','0063-wan-mapped-memory-planning.patch','0064-wan-reference-memory.patch','0065-image-prompt-series.patch','0066-fast-lossless-png.patch','0067-qwen-seed-group-denoiser.patch','0068-vae-single-frame-padding.patch','0069-minimax-video-staging.patch','0070-minimax-video-vae-frames.patch','0071-minimax-video-attention.patch','0072-minimax-packed-video-decode.patch','0073-minimax-audiovisual-output-spans.patch','0074-minimax-reference-ownership.patch','0075-minimax-device-epilogues.patch','0076-minimax-tiled-pixel-denormalization.patch','0077-minimax-output-failure-propagation.patch','0078-minimax-video-geometry-and-tiles.patch','0079-qwen-image-row-operations.patch','0080-qwen-normalized-scale.patch','0081-sampling-host-latents.patch','0082-lora-source-preparation.patch','0083-qwen-vae-first-frame-shortcuts.patch','0084-qwen-lora-rope.patch','0085-qwen-direct-prefix-cache.patch','0086-qwen-stream-reference-groups.patch','0087-qwen-edit-conditioning.patch','0088-qwen-bounded-cuda-reads.patch','0089-qwen-native-weight-reads.patch','0090-qwen-staged-fp8.patch','0091-qwen-planar-vae.patch','0092-qwen-reference-filter.patch','0093-qwen-simple-er-sde.patch','0094-minimax-w4a8.patch','0095-minimax-batch-projections.patch','0096-minimax-video-residency.patch','0097-minimax-energy.patch','0098-minimax-wide-tiles.patch', '0099-minimax-long-video.patch','0100-minimax-context-windows.patch','0101-minimax-window-recovery.patch','0102-minimax-window-prompts.patch','0103-minimax-motion-prefix.patch','0104-minimax-window-reuse.patch','0105-minimax-resume-conditioning.patch','0106-minimax-packed-window-state.patch','0107-minimax-register-codebook.patch','0108-minimax-decoder-head-views.patch','0109-minimax-long-webm.patch','0110-minimax-decoder-projections.patch','0111-minimax-direct-modulated-spans.patch','0112-minimax-wide-ffn-remainders.patch','0113-minimax-preview-tap.patch','0114-minimax-direct-flash-key.patch','0115-minimax-register-queries.patch','0116-minimax-normal-preview.patch','0117-minimax-video-projections.patch','0118-minimax-flash-workspace.patch','0119-minimax-early-webm.patch','0120-minimax-encoder-border.patch','0121-minimax-audio-prefix.patch','0122-minimax-imported-history.patch','0123-minimax-video-throughput.patch','0124-minimax-motion-reference.patch','0125-minimax-video-streaming.patch','0126-minimax-video-workspaces.patch','0127-minimax-video-projection-tiles.patch','0128-minimax-dense-attention.patch','0129-minimax-video-staging.patch','0130-minimax-flash4-prefetch.patch','0131-minimax-spatial-readback.patch','0132-minimax-video-encoder.patch','0133-minimax-packed-euler.patch') | ForEach-Object { Join-Path $repository "third_party/wildimage/patches/$_" }
    # Two blobs in b9d7176 contain literal CRLF even with autocrlf off.
    # Our patch contexts are LF. Normalize only pristine upstream blobs,
    # without relaxing whitespace checks on any of the overlays.
    foreach ($relative in 'src/convert.cpp', 'src/model/te/t5.hpp') {
        $path = Join-Path $SourceDirectory $relative
        $original = & git -C $SourceDirectory rev-parse "HEAD:$relative"
        if ($LASTEXITCODE) { throw "Missing upstream source: $relative" }
        $actual = & git -C $SourceDirectory hash-object --no-filters -- $relative
        if ($LASTEXITCODE) { throw "Cannot read upstream source: $relative" }
        if ($original -ne $actual) { continue }
        $utf8 = [Text.UTF8Encoding]::new($false, $true)
        $text = $utf8.GetString([IO.File]::ReadAllBytes($path))
        if ($text.Contains("`r`n")) {
            $normalized = Join-Path $temporaryDirectory ([IO.Path]::GetFileName($relative) + '.lf')
            [IO.File]::WriteAllText($normalized, $text.Replace("`r`n", "`n"), $utf8)
            Copy-ReplacingFile $normalized $path
        }
    }
    # Verify a fully prepared source in one pass. Partial installations still
    # use the forward / reverse checks below to determine what needs applying.
    & git -C $SourceDirectory apply --reverse --check $patches[-1] 2>$null
    $verifiedStack = ($LASTEXITCODE -eq 0) -and (Test-OverlaidPatch $patches -RequireAll)
    for ($i = 0; $i -lt $patches.Count; $i++) {
        $patch = $patches[$i]
        $patchName = [IO.Path]::GetFileName($patch)
        if(-not (Test-Path -LiteralPath $patch)) {throw "Native patch is absent: $patch"}
        $sourceInputs += File-Record $patch "third_party/wildimage/patches/$patchName"
        if ($verifiedStack) { continue }
        & git -C $SourceDirectory apply --check $patch 2>$null
        if ($LASTEXITCODE -eq 0) {
            Invoke-Checked 'git' @('-C', $SourceDirectory, 'apply', $patch) (Join-Path $BuildDirectory ($patchName+'.log')) | Out-Null
        } else {
            & git -C $SourceDirectory apply --reverse --check $patch 2>$null
            if ($LASTEXITCODE -ne 0 -and !(Test-OverlaidPatch $patches[$i..($patches.Count - 1)])) {
                throw "Native patch cannot be applied or verified as already applied: $patchName"
            }
        }
    }
    # The rate bound uses this pinned encoder's VP8LevelFixedCosts and
    # flatness penalty. Recheck the invariant before updating libwebp.
    if ($submodules['thirdparty/libwebp'] -ne '0c9546f7efc61eac7f79ae115c3f99c91c21c443') {
        throw 'Review the MiniMax VP8 score bounds for the new libwebp revision.'
    }
    $webpPatchName = 'third_party/wildimage/patches/libwebp/0001-vp8-score-bound.patch'
    $webpPatch = Join-Path $repository $webpPatchName
    $sourceInputs += File-Record $webpPatch $webpPatchName
    $encoderProbe = Join-Path $temporaryDirectory 'webp-encoder'
    New-Item -ItemType Directory -Force -Path $encoderProbe | Out-Null
    & git -C $encoderProbe init --quiet
    if ($LASTEXITCODE) { throw 'Could not prepare the isolated VP8 source.' }
    $probeQuant = Join-Path $encoderProbe 'quant_enc.c'
    Copy-ReplacingFile (Join-Path $SourceDirectory 'thirdparty/libwebp/src/enc/quant_enc.c') $probeQuant
    Invoke-Checked 'git' @('-C', $encoderProbe, 'apply', $webpPatch) (Join-Path $BuildDirectory 'vp8-encoder.log') | Out-Null
    $videoQuant = Join-Path $BuildDirectory 'wildimage-vp8.c'
    Copy-ReplacingFile $probeQuant $videoQuant

    $sourceInputs += File-Record $PSCommandPath 'scripts/build-wildimage.ps1'
    $sourceInputs += File-Record (Join-Path $PSScriptRoot 'cuda-toolkit.ps1') 'scripts/cuda-toolkit.ps1'
    # CMake can misdecode localized /showIncludes output. Probe the actual
    # compiler's UTF-8 prefix and override it after project/compiler detection.
    $includeHeader = Join-Path $probeDirectory 'wildimage-include-probe.h'
    $includeSource = Join-Path $probeDirectory 'wildimage-include-probe.cpp'
    'int wildimage_include_probe;' | Set-Content -LiteralPath $includeHeader -Encoding utf8
    '#include "wildimage-include-probe.h"' | Set-Content -LiteralPath $includeSource -Encoding utf8
    $probeInfo = [Diagnostics.ProcessStartInfo]::new($cl)
    $probeInfo.UseShellExecute = $false
    # Inherit the build's console code page, just like cl launched by Ninja.
    # CREATE_NO_WINDOW makes localized MSVC use a different byte encoding.
    $probeInfo.CreateNoWindow = $false
    $probeInfo.RedirectStandardOutput = $true
    $probeInfo.StandardOutputEncoding = [Text.Encoding]::UTF8
    foreach ($argument in @('/nologo', '/showIncludes', '/Zs', $includeSource)) { $probeInfo.ArgumentList.Add($argument) }
    $includeProbe = [Diagnostics.Process]::Start($probeInfo)
    try {
        $includeOutput = $includeProbe.StandardOutput.ReadToEnd()
        $includeProbe.WaitForExit()
        if ($includeProbe.ExitCode -ne 0) { throw 'MSVC include prefix probe failed.' }
    } finally { $includeProbe.Dispose() }
    $includeLine = ($includeOutput -split "`n" | Where-Object { $_.Contains($includeHeader) } | Select-Object -First 1)
    if (-not $includeLine) { throw 'MSVC did not report the include probe header.' }
    $includePrefix = $includeLine.Substring(0, $includeLine.IndexOf($includeHeader)).TrimEnd() + ' '
    $includeRules = Join-Path $probeDirectory 'msvc-includes.cmake'
    ('set(CMAKE_CL_SHOWINCLUDES_PREFIX [==[' + $includePrefix + ']==])') | Set-Content -LiteralPath $includeRules -Encoding utf8
    $sdpa = $null
    $sdpaDir = ''
    if ($MiniMaxAttentionPython) {
        if ($cudaMajor -ne '13' -or $CudaArchitectures -notmatch '(^|;)120a?(;|$)') {
            throw 'MiniMax dense attention requires a CUDA 13 SM120 build.'
        }
        $sdpa = Prepare-H3Attention $MiniMaxAttentionPython
        $sdpaDir = $sdpa.directory.Replace('\','/')
        foreach ($name in 'build-minimax-fa4.py', 'minimax-fa4-requirements.txt') {
            $sourceInputs += File-Record (Join-Path $repository "scripts/$name") "scripts/$name"
        }
    }
    $configureArguments = @("-DWILDIMAGE_VP8_QUANT=$($videoQuant.Replace('\', '/'))", "-DWILDIMAGE_H3_SDPA_DIR=$sdpaDir", '-S', $SourceDirectory, '-B', $cmakeDirectory, '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM=$($ninja.Replace('\', '/'))", "-DCMAKE_C_COMPILER=$($cl.Replace('\', '/'))", "-DCMAKE_CXX_COMPILER=$($cl.Replace('\', '/'))",
        "-DCMAKE_CUDA_COMPILER=$($nvcc.Replace('\', '/'))", "-DCUDAToolkit_ROOT=$($CudaDirectory.Replace('\', '/'))", "-DCMAKE_CUDA_HOST_COMPILER=$($cl.Replace('\', '/'))", '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_PROJECT_INCLUDE=$($includeRules.Replace('\', '/'))",
        # Invalidate objects created before the localized /showIncludes fix.
        # Their zero-entry Ninja dependency records otherwise stay valid forever.
        "-DCMAKE_C_COMPILER_LAUNCHER=$($CmakePath.Replace('\', '/'));-E;env;VSLANG=1033;WILDIMAGE_HEADER_DEPS=2",
        "-DCMAKE_CXX_COMPILER_LAUNCHER=$($CmakePath.Replace('\', '/'));-E;env;VSLANG=1033;WILDIMAGE_HEADER_DEPS=2",
        '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release', '-DCMAKE_C_FLAGS_DEBUG=/MDd /Ob0 /Od /RTC1 /Z7', '-DCMAKE_CXX_FLAGS_DEBUG=/MDd /Ob0 /Od /RTC1 /Z7',
        "-DCMAKE_INSTALL_PREFIX=$((Join-Path $BuildDirectory 'install').Replace('\', '/'))", "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures",
        '-DSD_BUILD_SHARED_LIBS=ON', '-DSD_BUILD_SHARED_GGML_LIB=OFF', '-DSD_BUILD_EXAMPLES=ON', '-DSD_SERVER_BUILD_FRONTEND=OFF',
        '-DSD_USE_SYSTEM_GGML=ON', '-DSD_USE_UPSTREAM_GGML=OFF', "-Dggml_DIR=$($imports.Replace('\', '/'))",
        '-DSD_CUDA=ON', '-DSD_WEBP=ON', '-DSD_WEBM=ON', '-DSD_USE_SYSTEM_WEBP=OFF', '-DSD_USE_SYSTEM_WEBM=OFF')
    # CuTe and the accelerated INT8/BF16 kernels check for SM80 at
    # dispatch. The TMA declaration in that translation unit cannot even
    # be compiled for Pascal. Use the existing GGML/cuBLAS paths there.
    if ($legacyOnly) {
        $configureArguments += '-DSD_CUDA_CUTLASS_PATH:PATH='
    } else {
        $configureArguments += "-DSD_CUDA_CUTLASS_PATH:PATH=$(($SourceDirectory + '/thirdparty/cutlass').Replace('\', '/'))"
    }
    Invoke-Checked $CmakePath $configureArguments (Join-Path $BuildDirectory 'configure.log') | Out-Null
    $rules = Get-Content -LiteralPath (Join-Path $cmakeDirectory 'CMakeFiles/rules.ninja') -Raw
    if (-not $rules.Contains('msvc_deps_prefix = ' + $includePrefix)) {
        throw 'MSVC include detection is inconsistent; refusing a native build with missing header dependencies.'
    }
    $preparation = @{ source_revision = $sourceRevision; ggml_revision = $ggmlRevision; submodules = $submodules; msvc_toolset = $MsvcVersion; ggml_max_name = 160; cuda_architectures = $CudaArchitectures; cuda_version = $cudaVersion; imported_files = $importedFiles; inputs = $sourceInputs }
    if ($legacyOnly) { $preparation.pre_sm70_headers = $legacyHeaders }
    $preparation | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $BuildDirectory 'build-inputs.json') -Encoding utf8
    if ($PrepareOnly) {
        Write-Output "WildImage prepared; no core/CUDA build started: $cmakeDirectory"
        return
    }

    Invoke-Checked $CmakePath @('--build', $cmakeDirectory, '--target', 'sd-cli', 'sd-server', '--parallel', "$Parallel") (Join-Path $BuildDirectory 'compile.log') | Out-Null
    foreach ($module in @('minimax_h3', 'qwen_image')) {
        $object = "CMakeFiles/stable-diffusion.dir/src/model/integrations/$module.cpp.obj"
        $dependencies = @(& $ninja -C $cmakeDirectory -t deps $object 2>&1) -join "`n"
        if ($LASTEXITCODE -ne 0 -or $dependencies -notmatch '#deps [1-9][0-9]*,' -or
            $dependencies -notmatch "model[/\\]diffusion[/\\]$module[^`r`n]*\.hpp") {
            throw "Header dependencies are missing for $module; refusing to install a potentially stale image runtime."
        }
    }
    $binaryDirectory = Join-Path $cmakeDirectory 'bin'
    foreach ($name in @('sd-cli.exe', 'sd-server.exe', 'stable-diffusion.dll')) {
        if (-not (Test-Path -LiteralPath (Join-Path $binaryDirectory $name))) { throw "Expected compiled output is absent: $name" }
    }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    if (Get-ChildItem -LiteralPath $Destination -File | Where-Object { $_.Name -match '^(cudart|cublas|cublasLt)64_(\d+)\.dll$' -and $Matches[2] -ne $cudaMajor }) {
        throw 'Use a clean destination when changing CUDA major versions.'
    }
    if (Get-ChildItem -LiteralPath $Destination -File -Filter 'cudnn*.dll' | Where-Object { !$sdpa -or $_.Name -notin $sdpa.files.name }) {
        throw 'Use a clean destination when changing the optional MiniMax cuDNN package.'
    }
    foreach ($file in Get-ChildItem -LiteralPath $BaseRuntimeDirectory -File) {
        if ($file.Name -eq 'wildimage-runtime.json') { continue }
        if ($file.Name -like 'cudnn*.dll') { continue }
        if ($CudaBackendPath -and ($file.Name -eq 'ggml-cuda.dll' -or $file.Name -match '^(cudart|cublas|cublasLt)64_\d+\.dll$')) { continue }
        Copy-ReplacingFile $file.FullName (Join-Path $Destination $file.Name)
    }
    if ($CudaBackendPath) {
        Copy-ReplacingFile $CudaBackendPath (Join-Path $Destination 'ggml-cuda.dll')
        $preparation.cuda_backend = File-Record $CudaBackendPath 'ggml-cuda.dll'
        foreach ($stem in @('cudart', 'cublas', 'cublasLt')) {
            $name = '{0}64_{1}.dll' -f $stem, $cudaMajor
            $vendor = @('bin/x64', 'bin') | ForEach-Object { Join-Path $CudaDirectory "$_/$name" } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
            if (-not $vendor) { throw "Missing CUDA runtime library: $name" }
            Copy-ReplacingFile $vendor (Join-Path $Destination $name)
        }
    }
    foreach ($name in @('sd-cli.exe', 'sd-server.exe', 'stable-diffusion.dll')) {
        Copy-ReplacingFile (Join-Path $binaryDirectory $name) (Join-Path $Destination $name)
    }
    $licenses = @{
        'thirdparty/libwebp/COPYING' = 'libwebp-COPYING.txt'
        'thirdparty/libwebp/PATENTS' = 'libwebp-PATENTS.txt'
        'thirdparty/libwebm/LICENSE.TXT' = 'libwebm-LICENSE.txt'
        'thirdparty/libwebm/PATENTS.TXT' = 'libwebm-PATENTS.txt'
        'thirdparty/oniguruma/COPYING' = 'oniguruma-COPYING.txt'
        'thirdparty/utf8proc/LICENSE.md' = 'utf8proc-LICENSE.md'
    }
    foreach ($relative in $licenses.Keys) { Copy-ReplacingFile (Join-Path $SourceDirectory $relative) (Join-Path $Destination $licenses[$relative]) }
    Invoke-Checked (Join-Path $Destination 'sd-cli.exe') @('--help') (Join-Path $BuildDirectory 'help.log') | Out-Null
    if ($sdpa) {
        foreach ($file in $sdpa.files) {
            Copy-ReplacingFile $file.source (Join-Path $Destination $file.name)
        }
        $preparation.minimax_sdpa = @{ flash_attention = '4.0.0b44'; cudnn = '9.29.0.40'; architecture = 'sm_120a' }
    }
    $files = @(Get-ChildItem -LiteralPath $Destination -File | Where-Object { $_.Name -ne 'wildimage-runtime.json' } | ForEach-Object { File-Record $_.FullName $_.Name })
    $manifest = @{ provider = 'stable-diffusion.cpp'; source = 'https://github.com/leejet/stable-diffusion.cpp'; revision = $runtimeRevision; upstream_revision = $sourceRevision; base_release = $baseManifest.release; base_archive_sha256 = $baseManifest.archive_sha256; features = @{ qwen_reference_groups = $true; qwen_direct_prefix = $true; qwen_lora_rope = $true; qwen_vae_first_frame_shortcut = $true; lora_source_preparation = $true; minimax_device_epilogues = $true; minimax_video_attention = $true; minimax_video_staging = $true; minimax_video_windows = $true; minimax_video_history = $true; minimax_window_cache = $true; minimax_history_trim = $true; minimax_history_cache = $true; minimax_history_resume = $true; minimax_live_projection = $true; minimax_normal_projection = $true; minimax_window_prompts = $true; lora_gate_swiglu = $true; qwen_seed_group_denoiser = $true; single_frame_vae_padding = $true; fast_lossless_png = $true; image_prompt_series = $true; qwen_stream_series = $true; image_series = $true; wan_diffusion_sage_fp8 = $true; wan_sage_fp8 = $true; wan_segment_conditioning = $true; wan_reader_headroom = $true; wan_vae_matrix_layout = $true; wan_direct_video_tiles = $true; wan_sparse_reference = $true; wan_stationary_prefix_cache = $true; wan_adaptive_decode_trial = $true; wan_mapped_read_ahead = $true; wan_attention_calibration = $true; wan_fused_rotary_keys = $true; wan_opportunistic_prefetch = $true; wan_video_staging = $true; wan_video_memory = $true; wan_encode_blocks = $true; wan_video_progress = $true; wan_extended_umt5 = $true; wan_openclip_vision = $true; inpaint_crop = $true; conditioning_cache = $true; ram_budget = $true; moss_edit = $true; gpu_memory_retry_exit = 75; ram_budget_exit = 76 }; build = $preparation; files = $files }
    if ($legacyOnly) {
        $manifest.features.wan_sage_fp8 = $false
        $manifest.features.wan_diffusion_sage_fp8 = $false
        $manifest.features.sage_attention_unavailable = $true
    }
    if ($sdpa) {
        $manifest.features.minimax_video_flash4 = $true
        $manifest.features.minimax_video_cudnn = $true
    }
    $manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $Destination 'wildimage-runtime.json') -Encoding utf8
    Write-Output "WildImage custom runtime prepared: $Destination"
} finally {
    [Console]::OutputEncoding = $originalOutputEncoding
    Get-ChildItem Env: | Where-Object { -not $originalEnvironment.ContainsKey($_.Name) } | ForEach-Object { [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process') }
    foreach ($name in $originalEnvironment.Keys) { [Environment]::SetEnvironmentVariable($name, $originalEnvironment[$name], 'Process') }
}
