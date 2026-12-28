# Runs run_seeds.py until outputs_seeds\complete.json exists; restarts it after a crash (it resumes at the last epoch).
# Start by hand (also after a reboot):
#   powershell -ExecutionPolicy Bypass -File D:\BSL_Research_Project\training\supervise_seeds.ps1
# To stop: create the file outputs_seeds\STOP, then end the python process.
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Here
$Out = Join-Path $Here "outputs_seeds"
New-Item -ItemType Directory -Force $Out | Out-Null
$Log = Join-Path $Out "supervisor.log"
function Write-Log([string]$m) { Add-Content -Path $Log -Encoding UTF8 -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) }
$mutex = New-Object System.Threading.Mutex($false, "Local\BSL_seeds_supervisor")
if (-not $mutex.WaitOne(0)) { Write-Log "another supervisor is already running - exiting"; exit 0 }
$env:PYTHONIOENCODING = "utf-8"
Write-Log "supervisor started (pid $PID)"
$crashes = 0
while (-not (Test-Path "$Out\complete.json") -and -not (Test-Path "$Out\STOP") -and $crashes -lt 15) {
    $t = Get-Date
    cmd /c "..\train_env\Scripts\python.exe -u run_seeds.py --seeds 1,2 >> outputs_seeds\console.log 2>&1"
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t).TotalMinutes, 1)
    Write-Log "run_seeds.py ended with code $code after $mins min"
    if ($code -ne 0) { if ($mins -gt 30) { $crashes = 1 } else { $crashes++ }; Start-Sleep -Seconds 60 }
}
Write-Log "supervisor finished (complete: $(Test-Path "$Out\complete.json"), crashes $crashes)"
$mutex.ReleaseMutex()
