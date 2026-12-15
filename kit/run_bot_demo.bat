@echo off
chcp 65001 >nul
cd /d %~dp0
if "%TELEGRAM_TOKEN%"=="" set /p TELEGRAM_TOKEN=Paste NEW bot token from BotFather (it is not saved): 
python alert_bot.py --demo
pause
