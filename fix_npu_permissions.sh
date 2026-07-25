#!/bin/bash
# =============================================================================
# 修复 NPU 设备权限 (需要 sudo)
# 运行: bash fix_npu_permissions.sh
# =============================================================================

echo "正在修复 NPU 设备权限..."

sudo chgrp HwHiAiUser /dev/davinci0 /dev/davinci_manager /dev/devmm_svm
sudo chmod 0660 /dev/davinci0 /dev/davinci_manager /dev/devmm_svm

echo "修复完成。当前权限:"
ls -la /dev/davinci0 /dev/davinci_manager /dev/devmm_svm

echo ""
echo "验证 NPU 是否可用:"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
