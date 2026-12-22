# M10 双 H20 验证与 top-k 采样偏差

2026-12-22，M10-T04 的采样分布问题已修复。以下复现数据记录修复前的行为。运行环境为两张 NVIDIA H20（算力 9.0）、驱动 580.105.08、CUDA Toolkit 13.0.88、GCC 13，Release 构建。每次只向测试进程暴露一张卡。

## 独立分布检查

每张卡各运行 1024 行，词表大小为 2048。令 token 1 和 2 的分数分别为 1 和 0，其余为 −10。设温度为 1，top-k 为 2，top-p 为 1，关闭惩罚。用种子 42 初始化 mt19937，对同一批随机数分别计算 GPU 输出和 CPU 逆累积分布结果。

| 结果 | token 1 | token 2 |
|---|---:|---:|
| CPU 按两个候选的 softmax 概率抽样 | 759 | 265 |
| GPU 0，sm80 算子编译为 sm_90a | 1024 | 0 |
| GPU 1，sm80 算子编译为 sm_90a | 1024 | 0 |

在项目根目录运行下列命令。探针使用 NVCC 直接实例化工作树中的 sm80 算子，独立于 NVRTC 测试和运行时调度。输出包含相同随机数下第二个候选的期望计数。

```sh
mkdir -p build/m10-h20
nvcc -std=c++20 -arch=sm_90a -DPAGE_TOKENS=64 -Ikernels/ops \
  -I"$CUDAToolkit_ROOT/include/cccl" bugs/M10-sampling-probe.cu \
  -o build/m10-h20/sample_probe
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES=$gpu build/m10-h20/sample_probe
done
```

## 原因与验收边界

`kernels/ops/sm80/sample.cuh` 修复前找到首个累计质量达到阈值的排名后，执行
`crossing == 0 ? 0 : crossing - 1`。两个候选的交叉排名为 0 或 1，两者都映射到 0。
冻结源码 `kernels/ops/inference.cu` 的 `distributed_prefix_sum` 计算包含当前项的前缀和，随后选取累计概率严格小于阈值的最大下标，默认下标为 0。此次只对 sm80 算子做了独立频次实验。

## 修复与回归

可移植采样先保留累计质量首次达到 top-p 的完整候选，再按保留质量重新缩放随机阈值，直接返回第一个达到该阈值的候选。贪心分支也在惩罚后执行。冻结参考源码及其 Hopper 提取版本保留原规则用于对照。

修复后，RTX 4080 SUPER 上的独立探针得到 759 和 265。两张 H20 和 RTX 4080 SUPER 上的 `TwoCandidateDistribution` 均逐个核对了 1024 个随机输入对应的 token，并检查了频次。`FixedDrawsMatchSortedCpuDistribution` 使用独立 CPU 排序及归一化计算覆盖温度、top-k、top-p 和回放。更多结果见 [M10 验证记录](../docs/M10.md)。
