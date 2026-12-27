[CmdletBinding()]
param(
    [ValidateSet('fixture','cuda')][string]$Backend = 'fixture',
    [switch]$Setup,
    [switch]$Direct,
    [switch]$Empty,
    [ValidateRange(1024,65535)][int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Setup) {
        wsl.exe -d Ubuntu -e bash scripts/setup.sh $Backend
        if ($LASTEXITCODE) { throw 'Ubuntu setup failed' }
        npm.cmd --prefix web ci
        if ($LASTEXITCODE) { throw 'Viewer setup failed' }
        npm.cmd --prefix web run build
        if ($LASTEXITCODE) { throw 'Viewer build failed' }
        return
    }
    $options = @('--backend', $Backend, '--port', "$Port")
    if ($Direct) {
        if ($Backend -ne 'cuda') { throw 'Direct attention requires -Backend cuda' }
        $options += '--direct'
    }
    if ($Empty) { $options += '--empty' }
    wsl.exe -d Ubuntu -e bash scripts/start.sh @options
    if ($LASTEXITCODE) { throw "BranchKV exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
