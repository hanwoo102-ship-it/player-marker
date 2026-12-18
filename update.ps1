# Football Motion Graphics updater (run via 업데이트.bat): pulls the newest version from GitHub
$ErrorActionPreference = "Continue"
$App  = Split-Path -Parent $MyInvocation.MyCommand.Path
$vpy  = Join-Path $env:LOCALAPPDATA "FootballMotion\venv\Scripts\python.exe"
Set-Location $App
# git: system git, otherwise the one bundled with GitHub Desktop
$git = (Get-Command git -ErrorAction SilentlyContinue).Source
if (-not $git) {
  $git = Get-ChildItem (Join-Path $env:LOCALAPPDATA "GitHubDesktop") -Recurse -Filter git.exe -ErrorAction SilentlyContinue |
         Where-Object { $_.FullName -like "*\cmd\git.exe" } | Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if ($git -and (Test-Path (Join-Path $App ".git"))) {
  Write-Host "Downloading the newest version from GitHub..."
  & $git pull --ff-only
} else {
  Write-Host "git not found -> downloading zip"
  $zip = Join-Path $env:TEMP "player-marker.zip"; $tmp = Join-Path $env:TEMP "player-marker-upd"
  Invoke-WebRequest "https://github.com/hanwoo102-ship-it/player-marker/archive/refs/heads/main.zip" -OutFile $zip
  Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
  Expand-Archive $zip $tmp -Force
  Copy-Item (Join-Path $tmp "player-marker-main\*") $App -Recurse -Force
}
if (Test-Path $vpy) { & $vpy -m pip install -q -r (Join-Path $App "requirements.txt") }
Write-Host ""
Write-Host "UPDATE DONE. Close the app (if open) and start it again from the desktop icon." -ForegroundColor Green
