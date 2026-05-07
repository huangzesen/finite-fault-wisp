---
name: finite-fault-inversion
description: >
  USGS NEIC finite-fault inversion (WISP) — 小波域滑移反演技艺。
  用于以矩张量+地震波形数据反演断层面滑移分布。
  含小波变换、模拟退火、正演建模、正则化、格林函数五模块。
  当人类提及 finite fault、WISP、地震滑移反演、USGS 有限断层、
  neic-finitefault、或需从地震数据反演断层面参数时，取此技。
version: 1.0.0
tags: [seismology, inversion, finite-fault, wavelet, USGS, WISP]
---

# 有限断层滑移反演 (Finite-Fault Inversion)

原 USGS NEIC WISP (Wavelet Inversion for SliP) 代码库的 Python 翻译。以小波域模拟退火反演断层面滑移振幅、滑动角、破裂时间与上升时间。

**文献引用**：Ji et al. (2002), Koch et al. (2019), Goldberg et al. (2022)。

## 快速使用

```python
from finite_fault_py.core.inversion import WISPInversion, InversionConfig

tensor = {
    "lat": -36.0, "lon": -73.0, "depth": 25.0,
    "centroid_lat": -35.8, "centroid_lon": -72.8,
    "moment_mag": 1.0e28, "time_shift": 15.0,
    "strike": 18, "dip": 18, "rake": 90,
}
inv = WISPInversion(tensor)
result = inv.run()
```

输出 `result` 为 dict，含 `model`（slip/rake/trup/trise/tfall 数组）、`moment`、`misfit` 等字段。

## 模块导览

| 模块 | 功用 | 来源 (Fortran) |
|------|------|----------------|
| `wavelet_transform.py` | 二进小波变换（自定义FFT + Meyer-Yamada滤波器组） | `wavelets.f95` |
| `simulated_annealing.py` | 模拟退火优化（Cauchy扰动 + Metropolis准则） | `annealing.f95` |
| `forward_modeling.py` | 正演建模（辐射花样 + GF卷积 + GNSS/InSAR） | `ffm_methods.f95` 等 |
| `regularization.py` | Laplace平滑算子（滑移场 + 时间场） | `regularization.f95` |
| `misfit.py` | 小波域波形失配 + 静态位移失配 | `misfit_eval.f95` |
| `green_functions.py` | FK格林函数（Haskell传播矩阵 + Bessel积分） | `src_dc_f95/` |
| `inversion.py` | 集成——串接上六模块为完整反演管线 | `inversion_chen_new.py` |

## 约束

- 须 NumPy、SciPy、ObsPy（`pip install obspy`）
- FK格林函数计算需完整速度模型，半空间边缘条件下较慢
- 源/接收器同层保护逻辑待完善
- 原 Fortran 编译器生成的二进制 GF 银行不可直接兼容——此 Python 版自行计算 GF

## 依赖安装

```bash
pip install numpy scipy obspy
```

## 进阶

各子模块皆有详细 docstring 与独立测试入口。可单独导入：

```python
from finite_fault_py.core.wavelet_transform import WaveletTransform
from finite_fault_py.core.simulated_annealing import SimulatedAnnealing
from finite_fault_py.core.forward_modeling import ForwardModeling
from finite_fault_py.core.green_functions import HaskellPropagator, fk_compute
```
