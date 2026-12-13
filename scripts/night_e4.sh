#!/usr/bin/env bash
# E4 夜间连跑：E4a（图片级过采样 13.5:1 → 3.1:1）→ E4b（类别加权 BCE，w ∝ 1/√freq），各 1 seed。
#
# 顺序执行而不是并行：单卡 6GB，两个进程会互相抢显存。
# 耗时估算（E0 实测 119.5 s/epoch @ 3833 张）：
#   E4a 训练列表 4475 行（+17% 迭代）→ 约 139 s/epoch × 100 ≈ 3.9 h
#   E4b 3833 行，损失多一次按类加权（可忽略）→ 约 3.3 h
#   合计 ≈ 7.2 h
# 任何一条失败都不中断后一条，最后用退出码汇总。
#
# 用法：bash scripts/night_e4.sh
# 结果：reports/e4a_oversample.csv、e4b_class_weight.csv
#       （每个 seed 跑完立刻落盘，中途被杀也留得下已完成的部分）
set -u
cd "$(dirname "$0")/.." || exit 1
PY="D:/miniconda3/envs/yolo/python.exe"

declare -a EXPS=(
  "e4a_oversample:runs_e4a.log"
  "e4b_class_weight:runs_e4b.log"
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

echo "=== [$(date '+%F %T')] E4 批次全部结束 fail=$fail ==="
exit $fail
