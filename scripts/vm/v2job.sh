#!/bin/bash
# 평가 v2 한 작업 (10-14): 창고 · 장면 종류 · 조건(respond/cv/wm/모델 경로) · 반복 번호
# 고정 지연 50ms(Orin 기준) · 반복별 난수 고정 · 출발 겹침 제거 · 최종 설정 C (혼합·경로 후보·교착 탈출·2.5m 0.6m/s·τ 0.05)
cd ~/agv/isaac && source ~/isaacsim-venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
D=~/agv/$1; E=$D/env.json; [ "$1" = fc ] && E=$D/fc_env.json
C=$3; W=$(cat ~/agv/wm_bev_v5c.best); N=$3
case $3 in wm:*) W=${3#wm:}; C=wm; N=wm_$(basename $(dirname $W)) ;; wm) N=wm_v5c ;; esac
[ $# -ge 5 ] && N=${N}_$(echo "${*:5}" | tr -dc a-z0-9)                       # 추가 옵션이 있으면 이름에 (예: --evade → _evade)
python logistics.py --v5 --eval5 --backout --swept --smooth --real-motion --types $2 --env $E --out $D --map racks \
    --conds $C --wm-ckpt $W --hybrid --pathcand --escape --hyb-slow 2.5:0.6 --tau 0.05 \
    --fixed-delay 50 --rep $4 --spawn-check --tag _v2_${N}_r$4_$2 "${@:5}" > ~/agv/v2/$(basename $1)_$2_${N}_r$4.log 2>&1
