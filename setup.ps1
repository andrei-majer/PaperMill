#requires -Version 5.1
<#
.SYNOPSIS
    Bootstrap a PaperMill environment on Windows: venv + MSVC runtime +
    GPU-matched PyTorch + requirements.txt.

.DESCRIPTION
    Captures the full install workflow so PaperMill runs from a clean machine:
      1. Installs the Microsoft Visual C++ Redistributable (PyTorch needs it;
         without it torch fails to load with WinError 126). Requires admin/UAC.
      2. Creates .venv with the system Python (3.11+).
      3. Installs the PyTorch build matching your hardware:
           NVIDIA -> CUDA index   Intel Arc/Iris -> XPU index   else -> CPU
      4. Installs the remaining dependencies from requirements.txt.
      5. Verifies torch can see your accelerator.

    The pinned PyTorch index (step 3) is installed BEFORE requirements.txt so
    pip keeps the GPU build instead of replacing it with the default wheel.

.PARAMETER Accelerator
    auto (default), cuda, xpu, or cpu. 'auto' detects NVIDIA / Intel GPUs.

.PARAMETER CudaIndex
    PyTorch CUDA wheel index used when -Accelerator is cuda. Defaults to cu124;
    confirm the right one for your driver at https://pytorch.org/get-started/locally/.

.PARAMETER VenvPath
    Where to create the virtualenv. Defaults to .venv in the repo. If the repo
    is in a cloud-synced folder (OneDrive/Dropbox), set this to a path outside
    it (e.g. -VenvPath C:\Users\<you>\venvs\papermill) so the venv isn't synced.

.EXAMPLE
    .\setup.ps1
.EXAMPLE
    .\setup.ps1 -Accelerator cpu
#>
[CmdletBinding()]
param(
    [ValidateSet('auto', 'cuda', 'xpu', 'cpu')]
    [string]$Accelerator = 'auto',
    [string]$CudaIndex = 'https://download.pytorch.org/whl/cu124',
    [string]$VenvPath = ''
)

$ErrorActionPreference = 'Stop'
$root   = $PSScriptRoot
# Default to an in-tree .venv. If the repo lives in a cloud-synced folder
# (OneDrive/Dropbox), pass -VenvPath to keep the ~50k-file venv out of sync.
$venv   = if ($VenvPath) { $VenvPath } else { Join-Path $root '.venv' }
$venvPy = Join-Path $venv 'Scripts\python.exe'

function Step($m) { Write-Host "`n[setup] $m" -ForegroundColor Cyan }
function Note($m) { Write-Host "[setup] $m" -ForegroundColor Yellow }

# 1. Microsoft Visual C++ Redistributable (required by PyTorch) ----------------
Step 'Checking Microsoft Visual C++ Redistributable...'
if (Test-Path 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64') {
    Note 'Already installed.'
} elseif (Get-Command winget -ErrorAction SilentlyContinue) {
    Note 'Installing via winget (will prompt for admin)...'
    winget install --id Microsoft.VCRedist.2015+.x64 -e --accept-source-agreements
} else {
    Note 'winget not found. Install manually: https://aka.ms/vs/17/release/vc_redist.x64.exe'
}

# 2. Virtual environment -------------------------------------------------------
Step 'Setting up virtual environment (.venv)...'
if (-not (Test-Path $venvPy)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv $venv }
    else { & python -m venv $venv }
}
& $venvPy -m pip install --upgrade pip --quiet

# 3. Detect accelerator --------------------------------------------------------
if ($Accelerator -eq 'auto') {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $Accelerator = 'cuda'
    } elseif (Get-CimInstance Win32_VideoController |
              Where-Object { $_.Name -match 'Intel.*(Arc|Iris)' }) {
        $Accelerator = 'xpu'
    } else {
        $Accelerator = 'cpu'
    }
}
Step "PyTorch target: $Accelerator"

# 4. Install the matching PyTorch build ---------------------------------------
switch ($Accelerator) {
    'cuda' {
        Note "Using CUDA index $CudaIndex (override with -CudaIndex if your driver differs)."
        & $venvPy -m pip install torch torchvision --index-url $CudaIndex
    }
    'xpu'  { & $venvPy -m pip install torch torchvision --index-url 'https://download.pytorch.org/whl/xpu' }
    'cpu'  { & $venvPy -m pip install torch torchvision --index-url 'https://download.pytorch.org/whl/cpu' }
}

# 5. Remaining dependencies ----------------------------------------------------
Step 'Installing requirements.txt...'
& $venvPy -m pip install -r (Join-Path $root 'requirements.txt')

# pytest is a dev-only dependency, so it is not in requirements.txt (which feeds
# the hash-pinned lock file). run_papermill.sh installs it the same way.
Step 'Installing pytest for the test suite...'
& $venvPy -m pip install pytest

# 6. Verify --------------------------------------------------------------------
Step 'Verifying PyTorch...'
& $venvPy -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('xpu available:', bool(getattr(torch, 'xpu', None)) and torch.xpu.is_available())"

Step 'Done. Launch the app with:'
Write-Host "    $venvPy run_api.py" -ForegroundColor Green
