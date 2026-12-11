#!/usr/bin/env bash
# E1 夜间连跑：E1a（只训头）→ E1b（冻结→解冻两段）→ E1c（分层 lr），各 1 seed。
#
# 顺序执行而不是并行：单卡 6GB，两个进程会互相抢显存。
# 每条 100 epoch @ 640/b8 ≈ 3.3 h（E0 实测 119.5 s/epoch），三条 ≈ 10 h，
# 正好一夜。任何一条失败都不会中断后面两条，最后用退出码汇总。
#
# 用法：bash scripts/night_e1.sh
# 结果：reports/e1_a_head_only.csv、e1_b_freeze_unfreeze.csv、e1_c_layerwise_lr.csv
#       （每个 seed 跑完立刻落盘，中途被杀也留得下已完成的部分）
set -u
cd "$(dirname "$0")/.." || exit 1
PY="D:/miniconda3/envs/yolo/python.exe"

declare -a EXPS=(
  "e1_a_head_only:runs_e1_a.log"
  "e1_b_freeze_unfreeze:runs_e1_b.log"
  "e1_c_layerwise_lr:runs_e1_c.log"
)

fail=0
for pair in "${EXPS[@]}"; do
  exp="${pair%%:*}"
  log="${pair##*:}"
  echo "=== [$(date '+%F %T')] ${exp} 开始 ==="
  "$PY" scripts/run.py "$exp" --seeds 0 > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    fail=1
    echo "=== [$(date '+%F %T')] ${exp} 失败 rc=$rc（继续下一条，日志见 ${log}）==="
  else
    echo "=== [$(date '+%F %T')] ${exp} 结束 rc=0 ==="
  fi
done

echo "=== [$(date '+%F %T')] E1 批次全部结束 fail=$fail ==="
exit $fail
