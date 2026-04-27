#!/bin/bash

# 获取脚本所在目录
BASE_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 并行任务数，默认为2
PARALLEL_NUM=${1:-2}

# 获取项目根目录 (假设此脚本位于 scripts/error_bar_experiment/ 下)
PROJECT_ROOT="$( cd "$BASE_DIR/../../" && pwd )"
echo "项目根目录: $PROJECT_ROOT"

# 切换到项目根目录，确保 run.py 和相对路径正确
cd "$PROJECT_ROOT"

echo "正在扫描 $BASE_DIR 下子文件夹中的所有 .sh 脚本..."

# 查找所有子目录下的 .sh 文件
find "$BASE_DIR" -mindepth 2 -name "*.sh" > task_queue.txt

TOTAL_TASKS=$(wc -l < task_queue.txt)

if [ "$TOTAL_TASKS" -eq 0 ]; then
    echo "未找到任何脚本任务！"
    exit 1
fi

echo "共发现 $TOTAL_TASKS 个任务脚本。"
echo "开始并行执行，并发数: $PARALLEL_NUM"

# 使用 xargs 进行并行调度
cat task_queue.txt | xargs -n 1 -P "$PARALLEL_NUM" -I {} bash -c "echo '[开始] {}'; bash '{}'; echo '[完成] {}'"

echo "所有任务执行完毕。"
rm task_queue.txt
