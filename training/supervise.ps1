# Keeps the BSL five-model training running until it is complete.
#
# - Runs run_all.py. It resumes from the last checkpoint, saved every epoch.
# - If Python exits with an error (out of memory, crash, killed), waits until at least
#   2 GB of RAM is free, then starts it again. Gives up after 30 crashes in a row.
# - Exit code 3 means another run_all.py is already running. In that case it waits,
#   and this does not count as a crash.
# - When outputs\run_complete.json exists, it removes the "BSL training auto-resume"
#   logon task, which restarts this script after a reboot, and stops.
#
# Run by hand:  powershell -ExecutionPolicy Bypass -File D:\BSL_Research_Project\training\supervise.ps1

param([int]$MaxCrashes = 30, [double]$MinFreeGB = 2.0)

$ErrorActionPreference = "Continue"
$TaskName = "BSL training auto-resume"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Here "..\train_env\Scripts\python.exe"
$Out = Join-Path $Here "outputs"
$Done = Join-Path $Out "run_complete.json"
$Log = Join-Path $Out "logs\supervisor.log"
$Console = Join-Path $Here "outputs_console.log"
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null

function Write-Log([string]$msg) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $Log -Value $line -Encoding UTF8
}

function Get-FreeGB {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round($os.FreePhysicalMemory / 1MB, 2)
}

function Remove-ResumeTask {
    try { Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction Stop; Write-Log "removed logon task '$TaskName'" } catch {}
}

# Only one supervisor at a time.
$mutex = New-Object System.Threading.Mutex($false, "Local\BSL_training_supervisor")
if (-not $mutex.WaitOne(0)) { Write-Log "another supervisor is already running - exiting"; exit 0 }

$env:PYTHONIOENCODING = "utf-8"
$env:TRANSFORMERS_VERBOSITY = "error"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
Set-Location $Here
Write-Log "supervisor started (pid $PID)"

$crashes = 0
while ($true) {
    if (Test-Path $Done) { Write-Log "training is complete"; Remove-ResumeTask; break }
    if ($crashes -ge $MaxCrashes) { Write-Log "gave up after $crashes crashes in a row - check outputs\logs\run_all.log"; Remove-ResumeTask; break }

    $waited = 0
    while ((Get-FreeGB) -lt $MinFreeGB) {
        if ($waited % 600 -eq 0) { Write-Log ("waiting for memory: {0} GB free, need {1} GB" -f (Get-FreeGB), $MinFreeGB) }
        Start-Sleep -Seconds 30; $waited += 30
    }

    Write-Log ("starting run_all.py ({0} GB free)" -f (Get-FreeGB))
    $start = Get-Date
    cmd /c "`"$Py`" run_all.py >> `"$Console`" 2>&1"
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)

    if ($code -eq 0) {
        if (Test-Path $Done) { continue }
        Write-Log "run_all.py exited normally after $mins min but the run is not complete - restarting"
        $crashes++
    } elseif ($code -eq 3) {
        Write-Log "another run_all.py is running - checking again in 2 min"
        Start-Sleep -Seconds 120
        continue
    } else {
        $crashes++
        Write-Log "run_all.py stopped with exit code $code after $mins min (crash $crashes/$MaxCrashes) - resuming in 60 s"
    }
    if ($mins -gt 30) { $crashes = [math]::Min($crashes, 1) }   # a long healthy run resets the crash counter
    Start-Sleep -Seconds 60
}
$mutex.ReleaseMutex()
Write-Log "supervisor finished"
