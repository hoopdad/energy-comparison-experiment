# Setup NVIDIA GPU + Ollama, then run the GPU+LLM sentiment benchmark.
#
#   powershell -ExecutionPolicy Bypass -File setup_and_benchmark.ps1
#   powershell -ExecutionPolicy Bypass -File setup_and_benchmark.ps1 -Model llama3.2:3b -Samples 300
#
# NOTE: ASCII only on purpose. Windows PowerShell 5.1 reads .ps1 files as
# ANSI unless they have a UTF-8 BOM, and characters like U+2713 decode into
# a curly quote that breaks the parser.

[CmdletBinding()]
param(
    [string]$Model = "llama3.2:3b",
    [int]$Samples = 300,
    [string]$LogFile = "benchmark_output.log",
    [switch]$KeepServer
)

$ErrorActionPreference = "Continue"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not [System.IO.Path]::IsPathRooted($LogFile)) {
    $LogFile = Join-Path $scriptDir $LogFile
}

function Log {
    param([string]$Message = "")
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function LogRaw {
    param($Content)
    if ($null -eq $Content) { return }
    $text = ($Content | Out-String).TrimEnd()
    if ($text) {
        Write-Host $text
        Add-Content -Path $LogFile -Value $text -Encoding UTF8
    }
}

function LogSection {
    param([string]$Title)
    Log ""
    Log ("=" * 60)
    Log $Title
    Log ("=" * 60)
}

function Test-OllamaUp {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" `
            -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# --- start fresh log -------------------------------------------------------
if (Test-Path $LogFile) { Remove-Item $LogFile -Force }
Log "Sentiment energy benchmark: GPU + Ollama setup"
Log "Script dir : $scriptDir"
Log "Model      : $Model"
Log "Samples    : $Samples"
Log "Log file   : $LogFile"

# --- Step 1: locate a Python interpreter -----------------------------------
LogSection "Step 1: Python"
$python = $null
foreach ($candidate in @("python", "python3", "py")) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if ($cmd) {
        $ver = & $candidate --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            $python = $candidate
            Log "[ok] Using '$candidate' ($ver)"
            break
        }
    }
}
if (-not $python) {
    Log "[fail] No Python interpreter found on PATH."
    Log "       Install from https://www.python.org/downloads/ (check 'Add to PATH')."
    exit 1
}

$benchScript = Join-Path $scriptDir "gpu_llm_sentiment.py"
if (-not (Test-Path $benchScript)) {
    Log "[fail] Benchmark script not found: $benchScript"
    exit 1
}
Log "[ok] Benchmark script found"

# --- Step 2: NVIDIA GPU ----------------------------------------------------
LogSection "Step 2: NVIDIA GPU"
$gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
       Where-Object { $_.Name -match "NVIDIA" }
if ($gpu) {
    foreach ($g in $gpu) {
        Log ("[ok] {0} (driver {1})" -f $g.Name, $g.DriverVersion)
    }
} else {
    Log "[warn] No NVIDIA adapter reported by Windows. Ollama will fall back to CPU."
}

# Keep this a plain string: Get-Command returns ApplicationInfo (.Path) but
# the filesystem fallback returns FileInfo (.FullName), and mixing them up
# silently yields $null.
$smi = $null
$smiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smiCmd) {
    $smi = $smiCmd.Source
} else {
    foreach ($p in @(
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe")) {
        if (Test-Path $p) { $smi = $p; break }
    }
}
if ($smi) {
    Log "[ok] nvidia-smi: $smi"
    LogRaw (& $smi --query-gpu=name,driver_version,memory.total,power.limit,compute_cap `
            --format=csv 2>&1)
    # Persistence mode keeps the driver loaded; needs admin, ignore failure.
    $isAdmin = ([Security.Principal.WindowsPrincipal] `
        [Security.Principal.WindowsIdentity]::GetCurrent()
        ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if ($isAdmin) {
        & $smi -pm 1 2>&1 | Out-Null
        Log "[ok] Requested persistence mode (admin session)"
    } else {
        Log "[info] Not admin: skipping persistence mode. Not required."
    }
} else {
    Log "[warn] nvidia-smi not on PATH. Live GPU power readings will be unavailable;"
    Log "       the benchmark will fall back to the --watts assumption."
}

# --- Step 3: Ollama --------------------------------------------------------
LogSection "Step 3: Ollama"
$ollama = $null
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaCmd) {
    $ollama = $ollamaCmd.Source
} else {
    foreach ($p in @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe")) {
        if (Test-Path $p) { $ollama = $p; break }
    }
}

if (-not $ollama) {
    Log "[warn] Ollama not installed."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Log "       Installing via winget (this can take a few minutes)..."
        LogRaw (winget install --id Ollama.Ollama -e --accept-source-agreements `
                --accept-package-agreements 2>&1)
        foreach ($p in @(
            "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
            "$env:ProgramFiles\Ollama\ollama.exe")) {
            if (Test-Path $p) { $ollama = $p; break }
        }
    }
}
if (-not $ollama) {
    Log "[fail] Ollama unavailable. Install from https://ollama.com/download then re-run."
    exit 1
}
Log "[ok] Ollama: $ollama"
LogRaw (& $ollama --version 2>&1)

# --- Step 4: server --------------------------------------------------------
LogSection "Step 4: Ollama server"
$startedByUs = $false
if (Test-OllamaUp) {
    Log "[ok] Server already listening on 127.0.0.1:11434 (reusing it)"
} else {
    Log "Starting 'ollama serve'..."
    $outLog = Join-Path $env:TEMP "ollama_serve.out.log"
    $errLog = Join-Path $env:TEMP "ollama_serve.err.log"
    $proc = Start-Process -FilePath $ollama -ArgumentList "serve" -PassThru `
        -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $startedByUs = $true
    Log "PID $($proc.Id); waiting up to 45s for readiness..."
    $ready = $false
    for ($i = 1; $i -le 45; $i++) {
        Start-Sleep -Seconds 1
        if (Test-OllamaUp) { $ready = $true; break }
    }
    if (-not $ready) {
        Log "[fail] Server did not become ready."
        LogRaw (Get-Content $errLog -Tail 20 -ErrorAction SilentlyContinue)
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
        exit 1
    }
    Log "[ok] Server ready after ${i}s"
}

# --- Step 5: model ---------------------------------------------------------
LogSection "Step 5: Model '$Model'"
$have = $false
try {
    $tags = (Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 10 `
             -UseBasicParsing).Content | ConvertFrom-Json
    $have = [bool]($tags.models | Where-Object { $_.name -eq $Model })
    if ($tags.models) {
        Log ("Installed models: " + (($tags.models | ForEach-Object { $_.name }) -join ", "))
    }
} catch {
    Log "[warn] Could not list models: $($_.Exception.Message)"
}

if ($have) {
    Log "[ok] Model already present"
} else {
    Log "Pulling '$Model' (first run downloads several GB)..."
    & $ollama pull $Model 2>&1 | ForEach-Object { LogRaw $_ }
    if ($LASTEXITCODE -ne 0) {
        Log "[fail] Pull failed with exit code $LASTEXITCODE"
        exit 1
    }
    Log "[ok] Pull complete"
}

# Warm the model so the benchmark does not pay load time, and confirm it answers.
Log "Warming model..."
try {
    $body = @{ model = $Model; prompt = "Reply with the word OK."; stream = $false } |
            ConvertTo-Json -Compress
    $warm = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post `
        -Body $body -ContentType "application/json" -TimeoutSec 300
    Log ("[ok] Model responded: " + ($warm.response -replace "\s+", " ").Trim())
} catch {
    Log "[warn] Warmup call failed: $($_.Exception.Message)"
}

# Record idle GPU power so J/item can be corrected for baseline draw.
if ($smi) {
    LogRaw (& $smi --query-gpu=utilization.gpu,power.draw,memory.used `
            --format=csv,noheader 2>&1)
}

# --- Step 6: benchmark -----------------------------------------------------
LogSection "Step 6: Benchmark"
Log "$python gpu_llm_sentiment.py --base-url http://127.0.0.1:11434/v1 --model $Model --n $Samples"
Log ""

# Sample GPU power in the background while the benchmark runs.
$powerSamples = Join-Path $scriptDir "gpu_power_samples.csv"
$sampler = $null
if ($smi) {
    if (Test-Path $powerSamples) { Remove-Item $powerSamples -Force }
    $sampler = Start-Job -ScriptBlock {
        param($smiPath, $outFile)
        # One-shot query per second and append, so samples survive Stop-Job
        # (a buffered 'nvidia-smi -l 1' pipe can be lost when the job is killed).
        while ($true) {
            $line = & $smiPath --query-gpu=timestamp,power.draw,utilization.gpu `
                --format=csv,noheader 2>$null
            if ($line) { Add-Content -Path $outFile -Value $line -Encoding ASCII }
            Start-Sleep -Seconds 1
        }
    } -ArgumentList $smi, $powerSamples
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $python $benchScript --base-url "http://127.0.0.1:11434/v1" --model $Model `
    --n $Samples 2>&1 | ForEach-Object { LogRaw $_ }
$exitCode = $LASTEXITCODE
$sw.Stop()

if ($sampler) {
    Stop-Job $sampler -ErrorAction SilentlyContinue
    Remove-Job $sampler -Force -ErrorAction SilentlyContinue
    if (Test-Path $powerSamples) {
        $draws = Get-Content $powerSamples |
                 ForEach-Object { ($_ -split ",")[1] } |
                 ForEach-Object { ($_ -replace "[^0-9.]", "") } |
                 Where-Object { $_ } |
                 ForEach-Object { [double]$_ }
        if ($draws.Count -gt 0) {
            $avg = ($draws | Measure-Object -Average).Average
            $max = ($draws | Measure-Object -Maximum).Maximum
            Log ""
            Log ("[ok] GPU power during run: avg {0:N1} W, peak {1:N1} W, {2} samples" `
                 -f $avg, $max, $draws.Count)
            Log ("     Re-run with --watts {0:N0} for a measured-power figure." -f $avg)
        }
    }
}

Log ""
if ($exitCode -eq 0) {
    Log ("[ok] Benchmark finished in {0:N1}s" -f $sw.Elapsed.TotalSeconds)
} else {
    Log "[fail] Benchmark exited with code $exitCode"
}

# --- Step 7: cleanup -------------------------------------------------------
LogSection "Step 7: Cleanup"
if ($startedByUs -and -not $KeepServer) {
    Stop-Process -Name "ollama" -Force -ErrorAction SilentlyContinue
    Log "[ok] Stopped the Ollama server this script started"
} else {
    Log "[info] Leaving the Ollama server running"
}

LogSection "Summary"
Select-String -Path $LogFile -Pattern "throughput:|energy:|accuracy:|per 1M|GPU power" |
    ForEach-Object { Write-Host $_.Line }
Log ""
Log "Full log: $LogFile"
exit $exitCode
