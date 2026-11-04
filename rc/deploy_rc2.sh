#!/bin/bash
# rc2 배포 (11-03): 모델(rc2 wm_3000) · car.py · car.json · 점검표 · 바탕화면 명령어 → Xavier, 점검 통과해야 재시작
set -e
cd "$(dirname "$0")/.."   # 저장소 루트
ssh xavier 'mkdir -p ~/rc/models/rc2'
# 시계 차이 기록 (11-03): Xavier 시계는 켤 때마다 1999년부터 시작 → 휴대폰 촬영 시각과 주행 기록을 맞출 때 쓴다
A0=$(date +%s.%N); X=$(ssh xavier 'date +%s.%N'); A1=$(date +%s.%N)
python3 -c "print(($A0+$A1)/2-$X)" > rc/xavier_clock_offset.txt
echo "Xavier 시계 차이 $(cat rc/xavier_clock_offset.txt)초 (AGX − Xavier)"
scp -q models/rc2/{wm_3000.pt,config.json,train_log.json} xavier:rc/models/rc2/
scp -q rc/README.md xavier:Desktop/RC카_명령어.md
ssh xavier 'cd ~/rc && (nohup python3 check_all.py > check_all.txt 2>&1 &)'
for i in $(seq 40); do o=$(ssh xavier 'grep "전체" ~/rc/check_all.txt' 2>/dev/null || true); [ -n "$o" ] && break; sleep 6; done
ssh xavier 'grep -v "^피하기\|Warning" ~/rc/check_all.txt | grep "실패\|전체"'
ssh xavier 'grep -q "전체 통과" ~/rc/check_all.txt' || { echo "점검 실패 — 재시작 안 함"; exit 1; }
ssh xavier 'cd ~/rc && for p in $(pgrep -f "^python3 car.py"); do kill $p; done; sleep 3; (nohup python3 car.py >> ~/rc/runs/car.log 2>&1 &); echo wm > mode_ctrl; rm -f mode_rule; echo "재시작 · 판단 방식: $(cat mode_ctrl)"'
