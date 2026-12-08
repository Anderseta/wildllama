#Requires -Version 7.2
param(
    [Parameter(Mandatory)][ValidateSet('Go', 'Native')][string]$Mode
)

if ($MyInvocation.InvocationName -ne '.') {
    throw 'Dot-source this script in the PowerShell session that will run the build.'
}

& {
    param($BuildMode)
    $ErrorActionPreference = 'Stop'

    function Read-BuildSetting([string]$Name) {
        $value = [Environment]::GetEnvironmentVariable($Name, 'User')
        if (-not $value) { $value = [Environment]::GetEnvironmentVariable($Name, 'Process') }
        return $value
    }

    function Import-BuildPath([string]$Name, [string]$Type = 'Leaf') {
        $value = Read-BuildSetting $Name
        if (-not $value -or -not [IO.Path]::IsPathFullyQualified($value) -or
            -not (Test-Path -LiteralPath $value -PathType $Type)) {
            throw "Set $Name to an existing absolute $Type path."
        }
        [Environment]::SetEnvironmentVariable($Name, $value, 'Process')
        return $value
    }

    $buildRoot = Import-BuildPath WILDLLAMA_BUILD_ROOT Container
    $tempDirectory = Join-Path $buildRoot 'tmp'
    New-Item -ItemType Directory -Path $tempDirectory -Force | Out-Null
    $env:TEMP = $env:TMP = $env:TMPDIR = $tempDirectory

    $prior = @($env:WILDLLAMA_BUILD_PATH_PREFIX -split ';' | Where-Object { $_ })
    foreach ($name in 'CC', 'CXX', 'INCLUDE', 'LIB', 'LIBPATH', 'CUDACXX', 'CUDAHOSTCXX',
                      'CL', '_CL_', 'CFLAGS', 'CXXFLAGS', 'CUDAFLAGS', 'LDFLAGS',
                      'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'NVCC_CCBIN',
                      'CMAKE_GENERATOR', 'CMAKE_GENERATOR_PLATFORM', 'CMAKE_GENERATOR_TOOLSET',
                      'VCToolsInstallDir', 'VCToolsVersion', 'VCToolsRedistDir', 'WindowsSdkDir',
                      'WindowsSDKVersion', 'WindowsSDKLibVersion', 'UniversalCRTSdkDir', 'UCRTVersion') {
        [Environment]::SetEnvironmentVariable($name, $null, 'Process')
    }

    if ($BuildMode -eq 'Go') {
        $go = Import-BuildPath WILDLLAMA_GO
        $gcc = Import-BuildPath WILDLLAMA_GCC
        $gxx = Import-BuildPath WILDLLAMA_GXX
        $env:CC = $gcc
        $env:CXX = $gxx
        $env:CGO_ENABLED = '1'
        $env:GOOS = 'windows'
        $env:GOARCH = 'amd64'
        $env:GOTOOLCHAIN = 'local'
        $env:GOTELEMETRY = 'off'
        $env:GOTMPDIR = $tempDirectory
        foreach ($name in 'GOCACHE', 'GOMODCACHE', 'GOPATH') { $null = Import-BuildPath $name Container }
        $prefix = @(Split-Path -Parent $go; Split-Path -Parent $gcc; Split-Path -Parent $gxx; Join-Path $env:GOPATH 'bin')
    } else {
        $cl = Import-BuildPath WILDLLAMA_CL
        $cmake = Import-BuildPath WILDLLAMA_CMAKE
        $ninja = Import-BuildPath WILDLLAMA_NINJA
        $nvcc = Import-BuildPath WILDLLAMA_NVCC
        $sdk = Import-BuildPath WILDLLAMA_WINDOWS_SDK Container
        $sdkVersion = Get-ChildItem -LiteralPath (Join-Path $sdk 'Include') -Directory |
            Where-Object {
                $_.Name -as [version] -and
                (Test-Path -LiteralPath (Join-Path $_.FullName 'um/Windows.h')) -and
                (Test-Path -LiteralPath (Join-Path $_.FullName 'ucrt/corecrt.h')) -and
                (Test-Path -LiteralPath (Join-Path $sdk "Lib/$($_.Name)/ucrt/x64/ucrt.lib")) -and
                (Test-Path -LiteralPath (Join-Path $sdk "Lib/$($_.Name)/um/x64/kernel32.lib")) -and
                (Test-Path -LiteralPath (Join-Path $sdk "bin/$($_.Name)/x64/rc.exe"))
            } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty Name
        if (-not $sdkVersion) { throw "No complete Windows x64 SDK under $sdk." }

        $clBin = Split-Path -Parent $cl
        $vc = [IO.Path]::GetFullPath((Join-Path $clBin '../../..'))
        $cuda = Split-Path -Parent (Split-Path -Parent $nvcc)
        $env:CC = $env:CXX = $cl
        $env:VSLANG = '1033'
        $env:CUDACXX = $nvcc
        $env:CUDAHOSTCXX = $cl
        $env:CUDA_PATH = $env:CUDA_HOME = $cuda
        $env:WILDLLAMA_CUDA_ARCHITECTURES = Read-BuildSetting WILDLLAMA_CUDA_ARCHITECTURES
        $env:CMAKE_GENERATOR = 'Ninja'
        $env:VCToolsInstallDir = $vc + '\'
        $env:VCToolsVersion = Split-Path -Leaf $vc
        $env:WindowsSdkDir = $env:UniversalCRTSdkDir = $sdk.TrimEnd('\', '/') + '\'
        $env:WindowsSDKVersion = $env:WindowsSDKLibVersion = $sdkVersion + '\'
        $env:UCRTVersion = $sdkVersion
        $env:INCLUDE = @("$vc\include", "$sdk\Include\$sdkVersion\ucrt", "$sdk\Include\$sdkVersion\shared",
            "$sdk\Include\$sdkVersion\um", "$sdk\Include\$sdkVersion\winrt", "$sdk\Include\$sdkVersion\cppwinrt") -join ';'
        $env:LIB = @("$vc\lib\x64", "$sdk\Lib\$sdkVersion\ucrt\x64", "$sdk\Lib\$sdkVersion\um\x64") -join ';'
        $env:LIBPATH = $env:LIB
        $redist = Read-BuildSetting WILDLLAMA_MSVC_REDIST
        if ($redist -and (Test-Path -LiteralPath $redist -PathType Container)) {
            $env:VCToolsRedistDir = $redist
        }
        $env:CUDA_CACHE_PATH = Join-Path $buildRoot 'cuda-cache'
        $prefix = @($clBin, "$sdk\bin\$sdkVersion\x64", "$cuda\bin", "$cuda\bin\x64",
            (Split-Path -Parent $cmake), (Split-Path -Parent $ninja))
    }

    $env:WILDLLAMA_BUILD_PATH_PREFIX = ($prefix | Select-Object -Unique) -join ';'
    $env:WILDLLAMA_BUILD_MODE = $BuildMode
    $env:Path = (@($prefix) + @($env:Path -split ';' | Where-Object { $_ -and $_ -notin $prior }) |
        Select-Object -Unique) -join ';'
} $Mode
