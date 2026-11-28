# Starts the MicroLLM chat. Double-click start_chat.bat, or run this script directly.
# Extra options override the ones below, e.g.:  .\chat\start_chat.ps1 --temp 0.2
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$Host.UI.RawUI.WindowTitle = 'MicroLLM chat'

$python = Join-Path $root '.venv\Scripts\python.exe'
foreach ($file in $python, "$root\chat\chat_model.pt", "$root\chat\tokenizer.json") {
    if (-not (Test-Path -LiteralPath $file)) {
        Write-Host "Missing file: $file" -ForegroundColor Red
        return
    }
}

Write-Host 'MicroLLM chat (temperature 0.5, up to 256 tokens per reply)' -ForegroundColor Cyan
Write-Host 'Wait for "you>", then type. /reset clears the history; an empty line quits.'
Write-Host 'Loading the model...'
& $python -W ignore chat\chat.py --model chat\chat_model.pt --tokenizer chat\tokenizer.json --temp 0.5 --max_new 256 @args
Write-Host 'Chat closed. Close this window, or run .\chat\start_chat.ps1 to start again.'
