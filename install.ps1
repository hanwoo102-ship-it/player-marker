# Football Motion Graphics installer (run via 설치하기.bat)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$App   = Split-Path -Parent $MyInvocation.MyCommand.Path
$Home2 = Join-Path $env:LOCALAPPDATA "FootballMotion"
$Venv  = Join-Path $Home2 "venv"
$Ckpt  = Join-Path $env:USERPROFILE ".footballmotion\checkpoints"
New-Item -ItemType Directory -Force -Path $Home2, $Ckpt | Out-Null
function Step($t) { Write-Host ""; Write-Host "==== $t ====" -ForegroundColor Cyan }

# 1. Python 3.12 -------------------------------------------------------------
Step "1/6 Python 3.12"
$py = $null
try { $v = & py -3.12 -c "import sys;print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0) { $py = $v.Trim() } } catch {}
if (-not $py) {
  $cand = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
  if (Test-Path $cand) { $py = $cand }
}
if (-not $py) {
  if (Get-Command winget -ErrorAction SilentlyContinue) {
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
  } else {
    $inst = Join-Path $env:TEMP "python-3.12.8-amd64.exe"
    Invoke-WebRequest "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" -OutFile $inst
    Start-Process $inst -Wait -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1"
  }
  $py = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
}
if (-not (Test-Path $py)) { throw "Python install failed" }
Write-Host "Python: $py"

# 2. venv ---------------------------------------------------------------------
Step "2/6 virtual environment"
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) { & $py -m venv $Venv }
$vpy = Join-Path $Venv "Scripts\python.exe"
& $vpy -m pip install --upgrade pip wheel setuptools

# 3. PyTorch (CUDA if an NVIDIA GPU is present) --------------------------------
Step "3/6 PyTorch"
$nvidia = $false
try { nvidia-smi -L 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $nvidia = $true } } catch {}
if ($nvidia) {
  Write-Host "NVIDIA GPU found -> CUDA build"
  & $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
} else {
  Write-Host "No NVIDIA GPU -> CPU build (tracking will be slower)"
  & $vpy -m pip install torch torchvision
}

# 4. SAM 2 + app libraries ------------------------------------------------------
Step "4/6 SAM 2 and libraries"
$env:SAM2_BUILD_CUDA = "0"
& $vpy -m pip install "https://github.com/facebookresearch/sam2/archive/refs/heads/main.zip"
& $vpy -m pip install -r (Join-Path $App "requirements.txt")

# 5. SAM 2.1 large weights ------------------------------------------------------
Step "5/6 SAM 2.1 model (about 900MB, first time only)"
$base = "https://dl.fbaipublicfiles.com/segment_anything_2/092824"
foreach ($m in @("sam2.1_hiera_large.pt", "sam2.1_hiera_base_plus.pt")) {
  $dst = Join-Path $Ckpt $m
  if (-not (Test-Path $dst) -or (Get-Item $dst).Length -lt 1000000) {
    Write-Host "downloading $m ..."
    Invoke-WebRequest "$base/$m" -OutFile "$dst.part"
    Move-Item -Force "$dst.part" $dst
  }
}

# 6. Desktop icon -----------------------------------------------------------------
Step "6/6 desktop icon"
$pyw = Join-Path $Venv "Scripts\pythonw.exe"
$desk = [Environment]::GetFolderPath("Desktop")
$lnk = Join-Path $desk ([string]([char]0xCD95) + [char]0xAD6C + " " + [char]0xBAA8 + [char]0xC158 + [char]0xADF8 + [char]0xB798 + [char]0xD53D + ".lnk")
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut($lnk)
$s.TargetPath = $pyw
$s.Arguments = "`"" + (Join-Path $App "launch.pyw") + "`""
$s.WorkingDirectory = $App
$s.IconLocation = (Join-Path $App "assets\app.ico") + ",0"
$s.Description = "Football tracking and motion graphics"
$s.Save()

# update shortcut on the desktop as well
$u = $ws.CreateShortcut((Join-Path $desk ([string]([char]0xCD95) + [char]0xAD6C + " " + [char]0xBAA8 + [char]0xC158 + [char]0xADF8 + [char]0xB798 + [char]0xD53D + " " + [char]0xC5C5 + [char]0xB370 + [char]0xC774 + [char]0xD2B8 + ".lnk")))
$u.TargetPath = Join-Path $App ([string]([char]0xC5C5) + [char]0xB370 + [char]0xC774 + [char]0xD2B8 + ".bat")
$u.WorkingDirectory = $App
$u.IconLocation = (Join-Path $App "assets\app.ico") + ",0"
$u.Save()

& $vpy -c "import torch,sam2,gradio,cv2;print('torch',torch.__version__,'cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
Write-Host ""
Write-Host "DONE. Desktop icon created: $lnk" -ForegroundColor Green
