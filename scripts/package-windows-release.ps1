param(
    [Parameter(Mandatory = $true)]
    [string]$Version,
    [string]$BuildDir = "build-sm61-unified",
    [string]$OutputDir = "dist",
    [string]$CudaBin = "",
    [string]$VcRedistDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$build = if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $root $BuildDir }
$output = if ([IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $root $OutputDir }
$safeVersion = $Version -replace '[^A-Za-z0-9._-]', '-'
$packageName = "Strata-Qwen-Pascal-$safeVersion-windows-x64-sm61"
$engine = Join-Path $build "strata-engine.exe"

if (-not (Test-Path -LiteralPath $engine -PathType Leaf)) {
    throw "Engine not found: $engine"
}
if (-not $CudaBin) {
    if (-not $env:CUDA_PATH) {
        throw "CUDA_PATH is not set; pass -CudaBin explicitly"
    }
    $CudaBin = Join-Path $env:CUDA_PATH "bin"
}

# The launchers always resolve the same path, even for a custom input build.
$bin = "build-sm61-unified"
$files = [ordered]@{ "$bin/strata-engine.exe" = $engine }
foreach ($dll in @("cublas64_12.dll", "cublasLt64_12.dll")) {
    $files["$bin/$dll"] = Join-Path $CudaBin $dll
}

# The standard unified binary uses the static MSVC runtime (/MT).
if ($VcRedistDir) {
    foreach ($dll in @("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll")) {
        $files["$bin/$dll"] = Join-Path $VcRedistDir $dll
    }
}

# Allowlist runtime files. Never copy an entire checkout, build tree or user profile.
$commit = git -C $root rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw "Cannot identify the source commit" }
$changes = git -C $root status --porcelain --untracked-files=normal
if ($LASTEXITCODE -ne 0) { throw "Cannot check the source working tree" }
$web = git -C $root ls-files -- serve/web
if ($LASTEXITCODE -ne 0 -or $web -notcontains "serve/web/index.html") { throw "Missing web UI" }
foreach ($file in @(
    "START-OPTIMIZED-PASCAL.bat",
    "START-HERE.bat",
    "tools/start_here.py",
    "tools/qwen4_gpu.py",
    "tools/qwen4_calibrate.py",
    "docs/qwen4-pcie.md",
    "RUN-QWEN4-PASCAL.bat",
    "BENCHMARK-QWEN4-PASCAL.bat",
    "SETUP-RUNTIME.bat",
    "requirements-runtime.txt",
    "BINARY-RELEASE.md",
    "SOURCE-PROVENANCE.md",
    "LICENSE",
    "data/expert-profile-qwen36.bin",
    "presets/qwen4-pascal-iq2-xxs.json",
    "docs/qwen4-pascal-benchmark.md",
    "docs/qwen4-mtp-benchmark.md",
    "docs/qwen4-portable-benchmark.md",
    "docs/qwen4-mtp-auto.md",
    "bench/results/qwen4-mtp-pascal-20261214.csv",
    "bench/results/qwen4-llama-b13171-32k-20261214.csv",
    "bench/results/qwen4-mtp-vram-20261214.csv",
    "tools/bench_qwen4_verify.py",
    "docs/qwen4-mtp-cpu-overlap-20261214.md",
    "docs/qwen4-mtp-experts-20261214.md",
    "docs/qwen4-mtp-iq3s-gu-20261214.md",
    "docs/qwen4-mtp-journal-20261214.md",
    "docs/qwen4-mtp-news-20261214.md",
    "docs/qwen4-mtp-window-20261214.md",
    "docs/qwen4-speculative-verification.md",
    "bench/results/qwen4-mtp-cpu-overlap-20261214.csv",
    "bench/results/qwen4-mtp-experts-20261214.csv",
    "bench/results/qwen4-mtp-iq3s-gu-20261214.csv",
    "bench/results/qwen4-mtp-iq3s-gu-kernel-20261214.csv",
    "bench/results/qwen4-mtp-journal-20261214.csv",
    "bench/results/qwen4-mtp-news-20261214.csv",
    "bench/results/qwen4-mtp-window-20261214.csv",
    "bench/results/qwen4-mtp-window-costs-20261214.csv",
    "bench/results/qwen4-speculative-verification-20261214.csv",
    "bench/results/qwen4-verifier-final-20261214.csv",
    "docs/qwen4-quant-compatibility.md",
    "bench/results/qwen4-pascal-2026-12-14.csv",
    "docs/qwen4-iq3s-decode.md",
    "bench/results/qwen4-ud-iq3-s-decode-2026-12-13.csv",
    "docs/qwen4-iq3s-round2.md",
    "bench/results/qwen4-ud-iq3-s-round2.csv",
    "docs/qwen4-iq3s-round3.md",
    "bench/results/qwen4-ud-iq3-s-round3.csv",
    "docs/qwen4-iq3s-round4.md",
    "bench/results/qwen4-ud-iq3-s-round4.csv",
    "docs/qwen4-iq3s-round5.md",
    "bench/results/qwen4-ud-iq3-s-round5.csv",
    "docs/qwen4-iq3s-round6.md",
    "bench/results/qwen4-ud-iq3-s-round6.csv",
    "docs/qwen4-long-prefill.md",
    "bench/results/qwen4-iq3s-long-2026-12-14.csv",
    "bench/results/qwen4-pascal-v0.2.5.csv",
    "bench/results/qwen4-quants-v0.2.5.csv",
    "bench/results/qwen4-ud-iq3-s-v0.2.5-short.csv",
    "docs/qwen4-iq3s-round7.md",
    "bench/results/qwen4-ud-iq3-s-round7.csv",
    "docs/qwen4-iq3s-round8.md",
    "bench/results/qwen4-ud-iq3-s-round8-turns.csv",
    "bench/results/qwen4-ud-iq3-s-round8.csv",
    "docs/qwen4-iq3s-round9.md",
    "bench/results/qwen4-ud-iq3-s-round9-decode-ms.csv",
    "bench/results/qwen4-ud-iq3-s-round9-kernels.csv",
    "bench/results/qwen4-ud-iq3-s-round9-prefill-ms.csv",
    "bench/results/qwen4-ud-iq3-s-round9.csv",
    "docs/qwen4-iq3s-round10.md",
    "bench/results/qwen4-ud-iq3-s-round10-kernels.csv",
    "bench/results/qwen4-ud-iq3-s-round10.csv",
    "tools/test_qwen4_decode_loan.py",
    "tools/bench_qwen4_pascal.py",
    "tools/check_qwen4_quant.py",
    "tools/bench_qwen4_kv.py",
    "tools/bench_qwen4_portable.py",
    "tools/download_qwen4_benchmark.py",
    "tools/prepare_qwen4_benchmark_runtime.py",
    "tools/run_qwen36_pascal_optimized.py",
    "tools/run_qwen4_pascal.py",
    "tools/gguf_reader.py",
    "tools/strata_tokenizer.py",
    "serve/__init__.py",
    "serve/chat_template.jinja",
    "serve/frontend.py",
    "serve/mcp.py",
    "serve/server.py",
    "serve/telemetry.py",
    "serve/winjob.py",
    "licenses/NVIDIA-CUDA-LICENSE.txt",
    "licenses/PolyStrata-LICENSE.txt",
    "licenses/THIRD-PARTY-NOTICES.md"
) + $web) {
    $files[$file] = Join-Path $root $file
}
$files["README.md"] = $files["BINARY-RELEASE.md"]
$files["licenses/ggml-LICENSE.txt"] = Join-Path $root "third_party/ggml/LICENSE"
foreach ($source in $files.Values) {
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing release file: $source" }
}

$buildInfo = [ordered]@{
    version = $Version
    git_commit = $commit
    working_tree_modified = [bool]$changes
    target = "windows-x64-cuda12.9-sm61"
    cuda_toolkit = "12.9"
    engine_sha256 = (Get-FileHash -LiteralPath $engine -Algorithm SHA256).Hash.ToLowerInvariant()
    model_included = $false
    presets = @("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_S", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-IQ3_XXS")
}
$sourceURL = "https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/blob/$commit"
$generated = @{ "BUILD-INFO.json" = ($buildInfo | ConvertTo-Json) }

# Stream straight into a single top-level ZIP folder. No stale staging files
# or deeply nested temporary paths, even with Windows PowerShell 5.1.
Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Force -Path $output | Out-Null
$zip = Join-Path $output "$packageName.zip"
$temp = Join-Path $output ([IO.Path]::GetRandomFileName())
$archive = [IO.Compression.ZipFile]::Open($temp, 'Create')
try {
    foreach ($file in $files.Keys) {
        $source = (Get-Item -LiteralPath $files[$file]).FullName
        if ($file -like "docs/*.md") {
            # Keep links between packaged reports local and point source links to this revision.
            $text = [IO.File]::ReadAllText($source)
            $generated[$file] = $text -replace '\]\(\.\./(src/|include/|engines/|bench/pascal_throughput\.cu|README\.md)', ("]($sourceURL/" + '$1')
            continue
        }
        [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $source, "$packageName/$file") | Out-Null
    }
    foreach ($file in $generated.Keys) {
        $writer = [IO.StreamWriter]::new($archive.CreateEntry("$packageName/$file").Open())
        try { $writer.WriteLine($generated[$file]) } finally { $writer.Dispose() }
    }
} finally {
    $archive.Dispose()
}
Move-Item -LiteralPath $temp -Destination $zip -Force
$digest = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
$hashFile = "$zip.sha256"
"$digest  $([IO.Path]::GetFileName($zip))" | Set-Content -LiteralPath $hashFile -Encoding ascii

Write-Host "Created $zip"
Write-Host "Created $hashFile"
