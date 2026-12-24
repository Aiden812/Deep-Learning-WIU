@echo off
rem SmileCheck SG (Expo) launcher — runs run.ps1 regardless of PowerShell execution policy.
rem Usage:  run.cmd [web|dev|phone]   (dev is the default; see run.ps1 header for switches)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
