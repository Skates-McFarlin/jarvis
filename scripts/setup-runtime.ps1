[CmdletBinding()]
param(
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'JarvisRuntime\b12977'),
    [string]$ModelDir = (Join-Path $env:USERPROFILE 'JarvisModels'),
    [switch]$Vision,
    [switch]$RuntimeOnly
)

$ErrorActionPreference = 'Stop'
$runtimeBase = 'https://github.com/ggml-org/llama.cpp/releases/download/b12977'
$modelBase = 'https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main'
$archives = [ordered]@{
    'llama-b12977-bin-win-cuda-12.4-x64.zip' = '0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591'
    'cudart-llama-bin-win-cuda-12.4-x64.zip' = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
}
$weights = [ordered]@{
    'Qwen3.5-9B-Q4_K_M.gguf' = '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'
    'Qwen3.5-9B-IQ4_XS.gguf' = '7e918aeca06c52bcb528ea6b04b4ec957e75ee8c0a73138854c0dfcf371ea429'
}
if ($Vision) {
    $weights.Remove('Qwen3.5-9B-Q4_K_M.gguf')
    $weights['mmproj-F16.gguf'] = 'f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f'
}

if ($RuntimeOnly) {
    $weights.Clear()
}

function Get-VerifiedFile([string]$Url, [string]$Target, [string]$Expected) {
    if (Test-Path -LiteralPath $Target -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $Target -Algorithm SHA256).Hash -ne $Expected) {
            throw "Existing file has a different SHA-256. Move it aside before retrying. $Target"
        }
        return
    }
    $partial = "$Target.part"
    & curl.exe --fail --location --retry 2 --connect-timeout 15 --continue-at - --output $partial $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Url (curl exit $LASTEXITCODE). Rerun to resume."
    }
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $Expected) {
        throw "SHA-256 mismatch. Inspect or move the partial file before retrying. $partial"
    }
    Move-Item -LiteralPath $partial -Destination $Target
}

$downloadDir = Join-Path $RuntimeDir 'downloads'
foreach ($directory in @($downloadDir, $ModelDir)) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($directory))
}
foreach ($archive in $archives.Keys) {
    $path = Join-Path $downloadDir $archive
    Get-VerifiedFile "$runtimeBase/$archive" $path $archives[$archive]
    Expand-Archive -LiteralPath $path -DestinationPath $RuntimeDir -Force
}
$server = Join-Path $RuntimeDir 'llama-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw "llama-server.exe was not found at $server after extracting the build."
}
foreach ($archive in $archives.Keys) {
    $path = Join-Path $downloadDir $archive
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        Remove-Item -LiteralPath $path -Force
    }
}
if ((Test-Path -LiteralPath $downloadDir -PathType Container) -and -not (Get-ChildItem -LiteralPath $downloadDir -Force)) {
    Remove-Item -LiteralPath $downloadDir -Force
}
foreach ($model in $weights.Keys) {
    Get-VerifiedFile "$modelBase/$model" (Join-Path $ModelDir $model) $weights[$model]
}
Write-Host "Server: $server"
Write-Host "Models: $ModelDir"
