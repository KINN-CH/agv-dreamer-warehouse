#!/bin/bash
# v6 수집 한 작업 (10-14): 창고 경로 · 첫 ep · 개수 — v5c 수집과 같은 조건 + 휘어 후진·크게 꺾기 (--rand-v6), 저장 wm_data6
cd ~/agv/isaac && source ~/isaacsim-venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
D=~/agv/$1
if [ "$(basename $D)" = logistics ]; then E=$D/simple_env.json; else E=$D/env.json; fi
python logistics.py --v5 --collect5 $3 --first $2 --env $E --out $D --map racks --swept --smooth --backout --real-motion --reach \
    --rand-v6 --data-dir wm_data6 > ~/agv/v2/collect6_$(basename $D)_$2.log 2>&1
