@echo off
rem 두올낫 웹 실행 : 더블클릭하면 서버가 켜지고, 준비가 끝나면 브라우저가 열림
rem 끌 때는 이 창에서 Ctrl + C 또는 창 닫기
cd /d "%~dp0"
if not defined PORT set PORT=8000
where python >nul 2>nul || (echo Python 을 찾지 못했어요. Python 3.13 을 설치하고 PATH 에 추가해 주세요. & pause & exit /b 1)
echo 두올낫 서버를 켜는 중이에요. 모델 불러오기에 10~20초 걸려요.
echo 준비가 끝나면 브라우저가 자동으로 열려요. 끌 때는 이 창을 닫으세요.
echo.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:%PORT%/ | Out-Null; Start-Process http://localhost:%PORT%/; break}catch{Start-Sleep 1}}"
python -I web\server.py
echo.
echo 서버가 꺼졌어요. 위에 나온 오류 메시지를 확인해 주세요.
pause
