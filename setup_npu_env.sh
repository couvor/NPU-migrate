#!/bin/bash
# =============================================================================
# NPU 环境初始化脚本
# 用法: source ./setup_npu_env.sh
# =============================================================================

echo "=== NPU 环境初始化 ==="

# 1. 加载 Ascend CANN 工具包环境
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    echo "[OK] Ascend CANN 工具包环境加载完成"
else
    echo "[ERROR] 找不到 CANN 工具包环境脚本"
fi

# 2. 补充 HCCL 库路径（torch_npu 需要）
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/hccl/lib64:$LD_LIBRARY_PATH

# 3. 检查 NPU 设备权限
DEVICE=/dev/davinci0
DEV_PERM=$(stat -c "%a %U:%G" $DEVICE 2>/dev/null)
echo "NPU 设备 $DEVICE 权限: $DEV_PERM"

if [ "$(stat -c %G $DEVICE 2>/dev/null)" != "HwHiAiUser" ]; then
    echo ""
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "  NPU 设备权限需要修复！"
    echo "  请运行以下命令（需要 sudo 密码）："
    echo ""
    echo "  sudo chgrp HwHiAiUser /dev/davinci0 /dev/davinci_manager /dev/devmm_svm"
    echo "  sudo chmod 0660 /dev/davinci0 /dev/davinci_manager /dev/devmm_svm"
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo ""
fi

# 4. 显示 NPU 信息
echo ""
echo "--- NPU 信息 ---"
npu-smi info 2>/dev/null || echo "npu-smi 暂不可用（可能需要修复设备权限）"

echo ""
echo "环境变量已设置完成。"
echo "LD_LIBRARY_PATH 已包含 Ascend 库路径。"
