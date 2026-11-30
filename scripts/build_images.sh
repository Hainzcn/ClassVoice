#!/usr/bin/env bash
# 在 WSL/Linux 里构建并自检课声镜像。镜像只在本地构建，不推送到任何镜像仓库。
#
#   bash scripts/build_images.sh            # web + gpu
#   bash scripts/build_images.sh web        # 只构建 web
#   IMAGE_BASE=myrepo/classvoice bash scripts/build_images.sh
#
# 注意：WSL 里项目通常挂在 /mnt/<盘符>/... 下，Docker 读写 /mnt 较慢，
# GPU 镜像的 torch 层可能耗时十几分钟，属正常。
set -euo pipefail

cd "$(dirname "$0")/.."
IMAGE_BASE="${IMAGE_BASE:-classvoice}"
TARGETS="${*:-web gpu}"
# 宿主机有 TUN/代理把 eth0 MTU 降到 1400 时，bridge 的 1500 会让 TLS 大包被丢，
# 表现为 pip 报 "SSLError: record layer failure"。用宿主网络构建可绕开。
BUILD_NETWORK="${BUILD_NETWORK:-host}"

if ! docker info >/dev/null 2>&1; then
  echo "Docker 不可用：确认 WSL 里 docker 服务已启动（sudo service docker start 或已启用 Docker Desktop 集成）" >&2
  exit 1
fi

echo "== 校验 compose 文件 =="
docker compose config -q
echo "ok"

for target in $TARGETS; do
  echo "== 构建 ${IMAGE_BASE}:${target}（network=${BUILD_NETWORK}）=="
  docker build --network "${BUILD_NETWORK}" -t "${IMAGE_BASE}:${target}" --target "${target}" .
done

echo "== 镜像体积 =="
docker images --filter "reference=${IMAGE_BASE}*" --format "table {{.Repository}}:{{.Tag}}\t{{.Size}}"

if printf '%s\n' $TARGETS | grep -qx web; then
  echo "== web 镜像自检：无模型、无 GPU 下跑自动测试 =="
  docker run --rm "${IMAGE_BASE}:web" python -m pytest tests -q
  echo "== web 镜像自检：健康检查 =="
  docker run --rm -d --name cv-selftest -p 18000:8000 "${IMAGE_BASE}:web" >/dev/null
  for _ in $(seq 1 30); do
    if curl -fsS -m 2 http://127.0.0.1:18000/api/health >/dev/null 2>&1; then
      echo "health ok: $(curl -fsS http://127.0.0.1:18000/api/health)"
      break
    fi
    sleep 2
  done
  docker rm -f cv-selftest >/dev/null
fi

if printf '%s\n' $TARGETS | grep -qx gpu; then
  echo "== gpu 镜像自检：torch 版本与 CUDA =="
  docker run --rm --gpus all "${IMAGE_BASE}:gpu" python -c "
import torch
print('torch', torch.__version__, '| cuda_build', torch.version.cuda, '| available', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
" 2>/dev/null || echo "跳过：宿主机缺少 nvidia-container-toolkit 或当前无显卡，镜像本身仍可用 CPU 运行"
fi

echo "完成。启动： docker compose up -d web"
