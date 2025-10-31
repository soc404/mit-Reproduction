#!/bin/sh
# LOG
# shellcheck disable=SC2230  # 禁用shellcheck检查，允许which命令使用
# shellcheck disable=SC2086  # 禁用shellcheck检查，允许变量未加引号展开
set -x  # 开启调试模式，显示执行的每条命令
# Exit script when a command returns nonzero state
set -e  # 任何命令返回非零状态时立即退出脚本
#set -o pipefail  # 注释掉的pipefail，如果启用会使管道中任何命令失败都导致整个管道失败

# 参数设置
exp_name=$1  # 实验名称（第一个参数）
config=$2    # 配置文件路径（第二个参数）
T=$3         # 线程数（第三个参数）

# 设置多线程环境变量（用于优化数值计算性能）
export OPENBLAS_NUM_THREADS=${T}
export GOTO_NUM_THREADS=${T}
export OMP_NUM_THREADS=${T}
export KMP_INIT_AT_FORK=FALSE  # 禁止在fork时初始化OpenMP

# 定义变量
PYTHON=python
dataset=scannet  # 使用ScanNet数据集
TRAIN_CODE=train.py  # 训练脚本
TEST_CODE=test.py    # 测试脚本

# 目录结构定义
exp_dir=Exp/${dataset}/${exp_name}  # 实验目录
model_dir=${exp_dir}/model          # 模型保存目录
result_dir=${exp_dir}/result        # 结果保存目录

now=$(date +"%Y%m%d_%H%M%S")  # 获取当前时间戳

export PYTHONPATH=.  # 设置Python路径为当前目录
#rm -rf /dev/shm/wbhu*  # 注释掉的清理共享内存命令

# 记录环境信息
echo $OMP_NUM_THREADS | tee -a ${exp_dir}/train-$now.log  # 记录线程数到日志
nvidia-smi | tee -a ${exp_dir}/train-$now.log            # 记录GPU状态到日志
which pip | tee -a ${exp_dir}/train-$now.log             # 记录pip路径到日志

# 训练阶段（从上次保存的模型继续训练）
$PYTHON -u ${exp_dir}/${TRAIN_CODE} \
  --config=${config} \
  save_path ${exp_dir} \
  resume ${model_dir}/model_last.pth.tar \
  2>&1 | tee ${exp_dir}/train-$now.log

if flase; then
# 测试阶段
#rm -rf /dev/shm/wbhu*  # 注释掉的清理共享内存命令
now=$(date +"%Y%m%d_%H%M%S")  # 更新时间戳

# 测试最后一个训练完成的模型
$PYTHON -u ${exp_dir}/${TEST_CODE} \
  --config=${config} \
  save_folder ${result_dir}/last \
  model_path ${model_dir}/model_last.pth.tar \
  2>&1 | tee -a ${exp_dir}/test_last-$now.log

# 测试性能最好的模型
$PYTHON -u ${exp_dir}/${TEST_CODE} \
  --config=${config} \
  save_folder ${result_dir}/best \
  model_path ${model_dir}/model_best.pth.tar \
  2>&1 | tee -a ${exp_dir}/test_best-$now.log
  fi