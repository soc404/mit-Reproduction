#!/bin/sh
# LOG 相关配置和日志功能
# shellcheck disable=SC2230  # 禁用shellcheck对which命令的检查
# shellcheck disable=SC2086  # 禁用shellcheck对引用的检查
set -x     # 调试模式：显示所有执行的命令
set -e     # 错误时立即退出脚本
#set -o pipefail  # 管道命令中任何一个失败则整个失败（被注释）

# 接收命令行参数
exp_name=$1  # 实验名称
config=$2    # 配置文件路径
T=$3         # 线程数量

# 设置线程相关的环境变量，控制并行计算
export OPENBLAS_NUM_THREADS=${T}  # OpenBLAS数学库线程数
export GOTO_NUM_THREADS=${T}      # GotoBLAS数学库线程数
export OMP_NUM_THREADS=${T}       # OpenMP并行线程数
export KMP_INIT_AT_FORK=FALSE     # 禁用KMP在fork时的初始化

# 定义常用变量
PYTHON=python                     # Python解释器
dataset=scannet                   # 数据集名称
TRAIN_CODE=train.py               # 训练代码文件名（未使用）
TEST_CODE=test.py                 # 测试代码文件名

# 定义目录结构
exp_dir=Exp/${dataset}/${exp_name}  # 实验主目录
model_dir=${exp_dir}/model        # 模型保存目录
result_dir=${exp_dir}/result      # 结果保存目录

now=$(date +"%Y%m%d_%H%M%S")      # 获取当前时间戳，用于日志命名

# 复制测试相关文件到实验目录
cp tool/test.sh tool/${TEST_CODE} ${exp_dir}

# 创建结果目录
mkdir -p ${result_dir}/last       # 最后一次模型的结果目录
mkdir -p ${result_dir}/best       # 最佳模型的结果目录

# 设置Python路径
export PYTHONPATH=.

# 清理共享内存中的临时文件（可能是之前运行留下的）
rm -rf /dev/shm/wbhu*

# =============================================================================
# 测试最后一次保存的模型（此部分被注释掉，不执行）
# =============================================================================
# 记录测试开始信息和系统状态
#echo $OMP_NUM_THREADS | tee -a ${exp_dir}/test_last-$now.log  # 记录线程数
#nvidia-smi | tee -a ${exp_dir}/test_last-$now.log             # 记录GPU状态
#which pip | tee -a ${exp_dir}/test_last-$now.log              # 记录pip路径

#rm -rf /dev/shm/wbhu*  # 清理共享内存（重复操作，被注释）
#now=$(date +"%Y%m%d_%H%M%S")  # 重新获取时间戳（被注释）
#$PYTHON -u ${exp_dir}/${TEST_CODE} \  # 使用无缓冲模式运行Python测试代码
#  --config=${config} \                # 指定配置文件
#  save_folder ${result_dir}/last \    # 指定结果保存文件夹
#  model_path ${model_dir}/model_last.pth.tar \  # 指定最后一次训练的模型路径
#  2>&1 | tee -a ${exp_dir}/test_last-$now.log  # 同时输出到屏幕和日志文件

# =============================================================================
# 测试最佳性能的模型（实际执行的部分）
# =============================================================================
# 记录测试开始信息和系统状态
echo $OMP_NUM_THREADS | tee -a ${"OMP_NUM_THREADS:"exp_dir}/test_last-$now.log  # 记录线程数
nvidia-smi | tee -a ${exp_dir}/test_best-$now.log             # 记录GPU状态
which pip | tee -a ${exp_dir}/test_best-$now.log              # 记录pip路径

$PYTHON -u ${exp_dir}/${TEST_CODE} \       # 使用无缓冲模式运行Python测试代码
  --config=${config} \                     # 指定配置文件路径
  save_folder ${result_dir}/best \         # 指定结果保存到best目录
  model_path ${model_dir}/model_best.pth.tar \  # 指定最佳性能的模型路径
  2>&1 | tee -a ${exp_dir}/test_best-$now.log  # 同时输出到屏幕和日志文件