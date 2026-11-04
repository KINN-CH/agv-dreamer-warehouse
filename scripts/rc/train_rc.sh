#!/bin/bash
# RC카 이어 학습 (10-29): VM 수집(--rc, Jetbot·RC카 30×20cm·카메라 3대) 끝나길 기다려 AGX로 모으고, v5c에서 1.5만 스텝 이어 학습 → 검증 → 처음 보는 창고 AUROC
cd "$(dirname "$0")/.."   # 저장소 루트
VM=${AGV_VM:?VM 주소를 AGV_VM 환경 변수로 지정 (예: user@host)}
until ssh -n $VM 'test -f ~/agv/q/rc.done'; do sleep 120; done
mkdir -p data/rc/train data/rc/unseen
for w in s001 s002 s003 s004 s005 s006 s007 s008; do rsync -a $VM:agv/wh/$w/wm_data_rc/ep*.npz data/rc/train/; done
for w in s101 s102; do rsync -a $VM:agv/wh/$w/wm_data_rc/ep*.npz data/rc/unseen/; done
echo "모음: 학습 $(ls data/rc/train | wc -l) · 처음 보는 창고 $(ls data/rc/unseen | wc -l) · $(du -sh data/rc | cut -f1) · AGX 여유 $(df -h /data | tail -1 | awk '{print $4}')"
U=$(id -u):$(id -g)
DK="docker run --rm --runtime nvidia --entrypoint bash -v "$PWD":/w -w /w cosmos3-edge:jetson -c"
$DK "python3 src/wm_bev.py --train --data /w/data/rc/train --out /w/results/rc/rc1 --steps 15000 --cont-scale 2 --term-frac 0.3 --chan-off R --cams 3 --bev-margin 0 --val-max 100 --init /w/results/v5c/model/wm_22000.pt --body-front 0.15 \
  && python3 src/wm_bev.py --eval --data /w/data/rc/train --out /w/results/rc/rc1; chown -R $U /w/results/rc" > results/rc/train_rc.log 2>&1
b=$(python3 -c "import json;L=json.load(open('results/rc/rc1/train_log.json'));print('wm_%d.pt'%max(L,key=lambda r:r['auroc'])['step'])")
$DK "python3 src/eval_gen6.py /w/results/rc/rc1/$b /w/data/rc/train /w/data/rc/unseen; python3 src/eval_gen6.py /w/results/v5c/model/wm_22000.pt /w/data/rc/train /w/data/rc/unseen" 2>&1 | grep -i "auroc\|wm_" > results/rc/eval_unseen.txt
echo "최고 $b · 끝 $(date)" >> results/rc/eval_unseen.txt
cat results/rc/eval_unseen.txt
