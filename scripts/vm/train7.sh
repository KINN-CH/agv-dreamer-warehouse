#!/bin/bash
# v7 모델 결합 (10-21): v5c와 같은 데이터·설정 + R 채널 = 등속 추적 2초 앞 위치(--cvch, 미리 계산한 data/v7cv_cache). 4만 스텝 · 검증 최고 단계 → 전체 검증 보정 → 처음 보는 창고 AUROC → VM 복사.
cd /data/ch/agv-wm
U=$(id -u):$(id -g)
DK="docker run --rm --runtime nvidia --entrypoint bash -v /data/ch/agv-wm:/w -w /w cosmos3-edge:jetson -c"
$DK "python3 src/wm_bev.py --train --out /w/results/v7/v7cv --data /w/data/v5c/train --steps 40000 --cont-scale 2 --term-frac 0.3 --chan-off R --cams 4 --bev-margin 0 --val-max 100 --cvch \
  && python3 src/wm_bev.py --eval --data /w/data/v5c/train --out /w/results/v7/v7cv; chown -R $U /w/results/v7/v7cv" > results/v7/v7cv.log 2>&1
b=$(python3 -c "import json;L=json.load(open('results/v7/v7cv/train_log.json'));print('wm_%d.pt'%max(L,key=lambda r:r['auroc'])['step'])")
$DK "python3 src/eval_gen6.py /w/results/v7/v7cv/$b /w/data/v5c/train /w/data/v5c/unseen/fc /w/data/v5c/unseen/s101 /w/data/v5c/unseen/s102" 2>&1 | grep AUROC > results/v7/train7_eval.txt
ssh -n <VM계정>@<VM주소> "mkdir -p ~/agv/wm_v7/v7cv" && scp -q results/v7/v7cv/{$b,config.json,train_log.json} <VM계정>@<VM주소>:agv/wm_v7/v7cv/
echo "v7cv 최고 $b → VM ~/agv/wm_v7/v7cv/ · 끝 $(date)" >> results/v7/train7_eval.txt
