#!/usr/bin/env bash
# E2 夜间连跑：320（b16）→ 960（b4），各 1 seed。
# 顺序执行而不是并行：单卡 6GB，两个进程会互相抢显存。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="D:/miniconda3/envs/yolo/python.exe"

echo "=== [$(date '+%F %T')] E2-320 开始 ==="
"$PY" scripts/run.py e2_scale_320 --seeds 0 > runs_e2_320.log 2>&1
rc1=$?
echo "=== [$(date '+%F %T')] E2-320 结束 rc=$rc1 ==="

echo "=== [$(date '+%F %T')] E2-960 开始 ==="
"$PY" scripts/run.py e2_scale_960 --seeds 0 > runs_e2_960.log 2>&1
rc2=$?
echo "=== [$(date '+%F %T')] E2-960 结束 rc=$rc2 ==="

exit $(( rc1 != 0 || rc2 != 0 ))
