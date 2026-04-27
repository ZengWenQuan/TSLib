#!/bin/bash

# --- 配置 ---
CHECKPOINT_DIR="./checkpoints"
MAX_ITEMS=20
SLEEP_INTERVAL=60 # 检查间隔，单位：秒

# --- 主逻辑 ---

# 确保目标目录存在
if [ ! -d "$CHECKPOINT_DIR" ]; then
  echo "错误: 目录 '$CHECKPOINT_DIR' 不存在。"
  exit 1
fi

echo "启动检查点监控脚本..."
echo "监控目录: $CHECKPOINT_DIR"
echo "最大项目数: $MAX_ITEMS"
echo "检查间隔: $SLEEP_INTERVAL 秒"
echo "按 Ctrl+C 停止脚本..."
echo "-------------------------------------"

while true; do
  # 获取目录下的项目数量 (ls -1 会列出所有文件和目录，每行一个)
  # 使用 find 更安全，可以处理带空格的文件名，并且可以精确控制深度
  current_count=$(find "$CHECKPOINT_DIR" -maxdepth 1 -mindepth 1 | wc -l)

  if [ "$current_count" -gt "$MAX_ITEMS" ]; then
    echo "$(date): 当前有 $current_count 个项目，超过最大值 $MAX_ITEMS，开始清理..."
    
    # 查找并删除最旧的项目
    # ls -tr1: -t 按时间排序, -r 反转顺序 (最旧的在前), -1 每行一个
    oldest_item=$(ls -tr1 "$CHECKPOINT_DIR" | head -n 1)
    
    # 确保找到了要删除的文件/目录
    if [ -n "$oldest_item" ]; then
      item_to_delete="$CHECKPOINT_DIR/$oldest_item"
      echo "正在删除最旧的项目: $item_to_delete"
      rm -rf "$item_to_delete"
      echo "删除完成。"
    else
      echo "警告: 无法确定要删除的最旧项目。"
    fi
    echo "-------------------------------------"
  fi

  # 等待下一个检查周期
  sleep "$SLEEP_INTERVAL"
done
