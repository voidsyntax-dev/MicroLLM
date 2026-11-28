@echo off
rem Opens a PowerShell window running start_chat.ps1 and keeps it open.
powershell.exe -NoProfile -NoExit -File "%~dp0start_chat.ps1" %*
