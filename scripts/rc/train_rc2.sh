#!/bin/bash
# rc2 (11-02): rc1에서 이어, RC 시뮬레이터 991편 + 실제 차 기록(좌우 뒤집기 포함 정답 84·부정 162, 2번 반복) 4000스텝, 250스텝마다 저장
#  → 500스텝마다 빼 둔 실제 주행 173~178로 '미리 경고'·'괜히 위험' 확인 (차에 올릴 기준: 미리 경고 rc1 8%보다 확실히 높고 괜히 위험 ≤ 6.6%)
cd "$(dirname "$0")/.."   # 저장소 루트
U=$(id -u):$(id -g)
DK="docker run --rm --runtime nvidia --network none --entrypoint bash -v "$PWD":/w -w /w cosmos3-edge:jetson -c"
$DK "python3 src/wm_bev.py --train --data /w/data/rc_mix2 --out /w/results/rc/rc2 --steps 4000 --save-every 250 --cont-scale 2 --term-frac 0.3 --chan-off R --cams 3 --bev-margin 0 --val-max 100 --init /w/results/rc/rc1/wm_6000.pt --body-front 0.15; chown -R $U /w/results/rc" > results/rc/train_rc2.log 2>&1
: > results/rc/eval_rc2.txt
for s in 500 1000 1500 2000 2500 3000 3500 4000; do
  $DK "python3 rc/eval_real.py /w/results/rc/rc2/wm_$s.pt /w/data/rc_real 173 174 175 176 177 178" 2>&1 | grep "^==" >> results/rc/eval_rc2.txt
done
echo "끝 $(date)" >> results/rc/eval_rc2.txt
