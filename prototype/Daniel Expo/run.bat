@echo off
rem Double-click to run SmileCheck SG (Expo): installs what's missing, rebuilds the web app when its
rem source has changed, then starts the server (web app + API) for this computer and the local network.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" web
pause
