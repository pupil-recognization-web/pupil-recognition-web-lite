#!/usr/bin/env bash
# 把文档同步到 U 盘（自动寻找 UBUNTU 开头的挂载点）
#   bash build_usb_quickstart.sh            # 自动找
#   bash build_usb_quickstart.sh /media/xxx/UBUNTU\ 22_0/YOLO/web   # 指定
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-}"

if [ -z "$DEST" ]; then
  for d in /media/*/UBUNTU*/YOLO/web /media/*/UBUNTU* /run/media/*/UBUNTU*; do
    [ -d "$d" ] && DEST="$d/$( [ "$(basename "$d")" = "web" ] && echo '' || echo 'YOLO/web')" && break
  done
fi
[ -n "$DEST" ] && [ -d "$DEST" ] || {
  echo "找不到 U 盘挂载点。请插上 U 盘，或用参数指定目标目录。"
  echo "当前挂载："; lsblk -o NAME,LABEL,MOUNTPOINT | grep -i ubuntu || echo "  （没有 UBUNTU 卷）"
  exit 1
}

FILES=(01_使用报告_轻量版.pdf 02_使用报告_专业版.pdf 03_技术报告_论文.pdf \
       04_部署手册.pdf 05_双版本介绍.pptx 06_采集协议.pdf 快速开始.txt)
for b in "${FILES[@]}"; do
  [ -f "$HERE/$b" ] && cp -f "$HERE/$b" "$DEST/" && printf '  %-24s → U盘\n' "$b"
done
sync
echo "完成：$DEST （$(ls "$DEST" | wc -l) 个文件）"
