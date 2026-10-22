#!/bin/bash
# 평가 A (10-18): 어려운 위험 종류만(emerge·hesitate·forklift·stopgo), 새 장면 번호 — 0단계 규약 그대로 (고정 지연 50ms·반복 0·출발 겹침 제거·설정 C)
# 사용: hard7.sh 창고경로 seed범위(a:b) 조건(respond|cv|wm:경로) 이름
cd ~/agv/isaac && source ~/isaacsim-venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
D=~/agv/$1; E=$D/env.json; [ "$1" = fc ] && E=$D/fc_env.json
C=$3; W=$(cat ~/agv/wm_bev_v5c.best); case $3 in wm:*) W=${3#wm:}; C=wm ;; cvwm:*) W=${3#cvwm:}; C=cvwm ;; esac
python logistics.py --v5 --eval5 --backout --swept --smooth --real-motion --types danger --eval-kinds emerge,hesitate,forklift,stopgo --eval-seeds $2 \
    --env $E --out $D --map racks --conds $C --wm-ckpt $W --hybrid --pathcand --escape --hyb-slow 2.5:0.6 --tau 0.05 \
    --fixed-delay 50 --rep 0 --spawn-check --tag _h7_$4_$(echo $2 | tr : _) > ~/agv/h7/$(basename $1)_$4_$(echo $2 | tr : _).log 2>&1
