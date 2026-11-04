#!/bin/bash
# AGX → Xavier 배포 (10-28): 주행 프로그램·모델·의존 코드 복사, scipy 확인, 부팅 시 자동 실행(crontab), 자체 검사
set -e
cd "$(dirname "$0")/.."   # 저장소 루트
X=xavier
ssh $X 'mkdir -p ~/rc/runs ~/rc/agv/src ~/rc/agv/isaac ~/rc/models/v5c'
scp -q rc/car.py rc/car.json $X:rc/
scp -q src/wm_bev.py $X:rc/agv/src/ && scp -q isaac/nav.py $X:rc/agv/isaac/
scp -q models/{wm_22000.pt,config.json,train_log.json} $X:rc/models/v5c/
ssh $X 'python3 -c "import scipy" 2>/dev/null || pip3 install --user scipy'
ssh $X '(crontab -l 2>/dev/null | grep -v "car.py"; echo "@reboot sleep 30; stty -F /dev/ttyACM0 -hupcl; cd ~/rc && python3 car.py >> ~/rc/runs/car.log 2>&1") | crontab -'
ssh $X 'cd ~/rc && python3 car.py --selftest && df -h / | tail -1'
