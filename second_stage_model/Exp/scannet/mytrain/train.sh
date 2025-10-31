#!/bin/sh
# LOG 相关配置和日志功能
# shellcheck disable=SC2230  # 禁用shellcheck对which命令的检查
# shellcheck disable=SC2086  # 禁用shellcheck对引用的检查
set -x     # 调试模式：显示所有执行的命令
# Exit script when a command returns nonzero state
set -e     # 错误时立即退出脚本
#set -o pipefail  # 管道命令中任何一个失败则整个失败（被注释）

# 接收命令行参数
exp_name=$1  # 实验名称
config=$2    # 配置文件路径
T=$3         # 线程数量

# 设置线程相关的环境变量，控制并行计算
export OPENBLAS_NUM_THREADS=${T}  # OpenBLAS数学库线程数
export GOTO_NUM_THREADS=${T}      # GOTO数学库线程数
export OMP_NUM_THREADS=${T}       # OpenMP并行线程数
export KMP_INIT_AT_FORK=FALSE     # 禁用KMP在fork时的初始化

# 定义常用变量
PYTHON=python3                    # Python3解释器
dataset=scannet                   # 数据集名称（ScanNet）
TRAIN_CODE=train.py               # 训练代码文件名
TEST_CODE=test.py                 # 测试代码文件名

# 定义目录结构
exp_dir=Exp/${dataset}/${exp_name}  # 实验主目录
model_dir=${exp_dir}/model        # 模型保存目录
result_dir=${exp_dir}/result      # 结果保存目录

now=$(date +"%Y%m%d_%H%M%S")      # 获取当前时间戳，用于日志命名

# 创建必要的目录结构
mkdir -p ${model_dir} ${result_dir}        # 创建模型和结果主目录
mkdir -p ${result_dir}/last       # 最后一次模型的结果目录
mkdir -p ${result_dir}/best       # 最佳模型的结果目录

# 复制训练和测试相关文件到实验目录（用于记录和复现）
cp tool/train.sh tool/${TRAIN_CODE} ${config} tool/test.sh tool/${TEST_CODE} ${exp_dir}

# 设置Python路径为当前目录
export PYTHONPATH=.

# 清理共享内存中的临时文件（可能是之前运行留下的）
rm -rf /dev/shm/wbhu*

# 记录训练开始信息和系统状态
echo $OMP_NUM_THREADS | tee -a ${exp_dir}/train-$now.log  # 记录线程数到训练日志
nvidia-smi | tee -a ${exp_dir}/train-$now.log             # 记录GPU状态到训练日志
which pip | tee -a ${exp_dir}/train-$now.log              # 记录pip路径到训练日志

# 在 train.sh 的 Python 命令前添加这些行
echo "Debug: config parameter = ${config}" | tee -a ${exp_dir}/train-$now.log
echo "Debug: exp_dir = ${exp_dir}" | tee -a ${exp_dir}/train-$now.log

# =============================================================================
# 执行模型训练
# =============================================================================
# 使用无缓冲模式运行Python训练代码
# 指定配置文件路径
# 指定模型和结果的保存路径
$PYTHON -u ${exp_dir}/${TRAIN_CODE} \
  --config=${config} \
  save_path ${exp_dir} \
  2>&1 | tee -a ${exp_dir}/train-$now.log

if false; then
# =============================================================================
# 训练完成后进行测试
# =============================================================================
#rm -rf /dev/shm/wbhu*  # 清理共享内存（被注释的重复操作）

# 重新获取当前时间戳，用于测试日志命名
now=$(date +"%Y%m%d_%H%M%S")

# =============================================================================
# 测试最后一次保存的模型
# =============================================================================
# 使用无缓冲模式运行Python测试代码
# 指定配置文件路径
# 指定结果保存到last目录
# 指定最后一次训练的模型路径
$PYTHON -u ${exp_dir}/${TEST_CODE} \
  --config=${config} \
  save_folder ${result_dir}/last \
  model_path ${model_dir}/model_last.pth.tar \
  2>&1 | tee -a ${exp_dir}/test_last-$now.log

# =============================================================================
# 测试最佳性能的模型
# =============================================================================
# 使用无缓冲模式运行Python测试代码
# 指定配置文件路径
# 指定结果保存到best目录
# 指定最佳性能的模型路径
$PYTHON -u ${exp_dir}/${TEST_CODE} \
  --config=${config} \
  save_folder ${result_dir}/best \
  model_path ${model_dir}/model_best.pth.tar \
  2>&1 | tee -a ${exp_dir}/test_best-$now.log
  fi