#!/bin/bash
# 작업 줄(명령)을 차례로 실행: 이 큐 동시 수 ≤ ~/agv/q/<이름>.slots, 전체 Isaac ≤ 7, 시작 간격 30초. 사용: qrun.sh 이름 (작업 파일 ~/agv/q/<이름>.jobs)
Q=$1
while IFS= read -r line; do
  [ -z "$line" ] && continue
  while true; do
    mine=$(jobs -rp | wc -l); slots=$(cat ~/agv/q/$Q.slots 2>/dev/null || echo 1)
    total=$(pgrep -fc "python logistics.py")
    [ $mine -lt $slots ] && [ $total -lt 7 ] && break
    sleep 15
  done
  bash -c "$line" &
  sleep 30
done < ~/agv/q/$Q.jobs
wait; echo 끝 $(date) > ~/agv/q/$Q.done
