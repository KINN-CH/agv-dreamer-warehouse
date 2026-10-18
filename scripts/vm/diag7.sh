#!/bin/bash
# v7 원인 분석 (10-16): 한 장면을 0단계 규약 그대로(고정 지연 50ms·반복 0 난수·출발 겹침 제거·설정 C) 다시 돌리며 입력·후보·판단을 pkl로 (--dump-data --log-look)
# 사용: diag7.sh 창고경로 ri:seed:type 모델경로 이름
cd ~/agv/isaac && source ~/isaacsim-venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
D=~/agv/$1; E=$D/env.json; [ "$1" = fc ] && E=$D/fc_env.json
s=$(echo $2 | cut -d: -f2); t=$(echo $2 | cut -d: -f3)
python logistics.py --v5 --eval5 --backout --swept --smooth --real-motion --only $2 --eval-seeds $s:$((s+1)) --types $t --env $E --out $D --map racks \
    --conds wm --wm-ckpt $3 --hybrid --pathcand --escape --hyb-slow 2.5:0.6 --tau 0.05 \
    --fixed-delay 50 --rep 0 --spawn-check --log-look --dump-data --tag _diag7_$4 > ~/agv/diag7/$4.log 2>&1
