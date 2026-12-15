#!/bin/sh
cd "$(dirname "$0")"
if [ -z "$TELEGRAM_TOKEN" ]; then printf "Вставьте НОВЫЙ токен из BotFather (не сохраняется): "; stty -echo; read TELEGRAM_TOKEN; stty echo; echo; export TELEGRAM_TOKEN; fi
python3 alert_bot.py --demo
