# OpenRR

[English](README.md) | [Português (Brasil)](README.pt-BR.md) | 简体中文

> **本项目已结束。** 最后一个版本是 0.2.4，于 2026 年 12 月发布。它仍可使用和下载，但已无人维护：不会再有修复，也不会支持新的驱动或游戏，
> issue 和 pull request 可能得不到回复。
>
> 代码是以 GPL-3.0-or-later 发布的自由软件。欢迎 fork：请保留许可证和署名，并使用你自己的名称。请从 [BUILDING.md](BUILDING.md) 开始，
> 另见[已知问题](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)和[未来的驱动](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md)（英文）。

> 本中文说明由非母语者撰写，尚未经过母语者审校。如有不准确或不自然之处，欢迎指正。

OpenRR 在 AMD Radeon RX 9000 系列显卡（RDNA4）上运行 NVIDIA DLSS Ray Reconstruction（光线重建）的网络
（`nvngx_dlssd.dll` 310.9.1，预设 F），所有 kernel 均为从零编写。它是 OpenNR 项目的光线重建运行时，运行在
[OpenNR 的 OptiScaler 分支](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) 中：游戏请求 DLSS Ray
Reconstruction 时，由 OptiScaler 把画面交给 OpenRR。RX 7000 系列显卡和 RDNA3 / RDNA 3.5 核显为实验性支持。

**状态：** 0.2.4，最后一个版本，2026 年 12 月。通过 Proton 运行的 Linux 为实验性支持。

Copyright (c) 2026 Matheus Ferreira de Souza。许可证：GPL-3.0-or-later；0.1.7 及更早版本为 MIT（见[许可证](#许可证)）。

Discord：<https://discord.gg/2Tvt9KNWTt> · Ko-fi：<https://ko-fi.com/T6T213OVFE>

## 运行要求

- **显卡**：RX 9000 系列（RDNA4）。RX 7000 系列和 RDNA3 / RDNA 3.5 核显（Radeon 780M、890M、8060S）为实验性支持，
  使用为 RDNA3 编译的 kernel。暂不支持其他显卡。
- **驱动**：AMD Adrenalin 26.11.2 或更新版本。比本版本更新的驱动请见
  [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md)（英文）。在 Linux 上使用 Mesa 的 RADV：见
  [OpenNR on Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.md)（英文）。
- **游戏**：使用 DLSS Ray Reconstruction 的 D3D12 或 Vulkan 游戏。
- **NVIDIA 文件**：`nvngx_dlssd.dll` 310.7.128、310.9.0、310.9.1 或 310.9.16。游戏启动时，OpenRR 从这个文件构建权重。
  如果游戏自带其他版本，光线重建会保持使用 FSR-RR。本项目不分发任何 NVIDIA 文件。

## 安装与使用

使用 [OpenNR 安装器](https://github.com/zmodelerlover/OpenNR-Installer/releases)。在 OptiScaler 路线中，RX 9000 默认
勾选 OpenRR。安装器会把 `OpenNrRrRuntime.dll` 和 `opennr-rr\shaders\` 放到 OptiScaler 旁边；如果游戏没有 310.9.1 的
DLL，也会一并添加。在 RX 7000 和 RDNA3 / RDNA 3.5 核显上它是实验性的，默认不勾选；这些显卡还会安装
`opennr-rr\shaders-gfx11\`。

游戏中，OpenRR 的设置位于 OptiScaler 的 `[OpenNR-RR]` 段和 Insert 菜单的超分列表中。

三种模式，可在菜单中选择，或在 `[OpenNR-RR]` 中用 `Mode` 设置（`new`、`fast`、`legacy`），切换即时生效：

- **New**（默认）：开销更低的 kernel。
- **Fast（实验性）**：在 New 的基础上进一步精简，网络最深的几层读取上一帧的结果。
- **Legacy**：最接近 NVIDIA 的 kernel。

**FP8（实验性）**，默认关闭：菜单中模式下方的复选框，或 `[OpenNR-RR]` 中的 `Fp8`。在 RX 9000 上以 FP8 运行 New 和
Fast 网络的一部分（GPU 耗时约减少 1-2%），切换即时生效；第一次开启时会在后台编译其 kernel。非常亮的高光点（火花、小光源）
可能看起来略有不同。Legacy 忽略此选项，RX 7000 显卡不支持。

**SSS guide values**（菜单，或 `[OpenNR-RR]` 中的 `ClampSssGuide`），默认关闭："Clamp negatives" 可以让《生化危机：安魂曲》
中玻璃上的噪点在近处不那么明显。这只是变通办法：游戏是有意提供这些数值的。

## 官方 OptiScaler 插件（`openrr-amd.asi`）

OpenRR 也以 ASI 插件的形式提供给官方 OptiScaler 使用，由 TheAutomatic 编写（他的 OpenRR-ASI 分支），并已合并到本仓库。
插件内含运行时，因此不需要 `OpenNrRrRuntime.dll`。

- 把 `openrr-amd.asi` 放进 OptiScaler 的 `plugins` 文件夹，并把 `openrr-amd.ini` 和 `openrr-amd` 文件夹（kernel 和
  菜单文本）放在 OptiScaler 旁边。在 `OptiScaler.ini` 中设置 `LoadAsiPlugins=true`。游戏需要 `nvngx_dlssd.dll`
  310.7.128、310.9.0、310.9.1 或 310.9.16。支持的显卡与分支路线相同。
- OptiScaler 0.10（带插件 API 的 nightly 版本）：OpenRR 注册为 Ray Reconstruction 提供程序，并在 OptiScaler 菜单的
  PLUGINS 下添加 OpenRR 标签页（状态、设置、Re-init Upscaler 按钮）。标签页提供英文、简体中文、日文和韩文（`Language`）。
- OptiScaler 0.9.5 及更早版本（没有插件 API）：OpenRR 像以前一样从 OptiScaler 的 NGX 入口接管 Ray Reconstruction。
  这时游戏内没有标签页，设置都在 `openrr-amd.ini` 中。
- OpenNR 的 OptiScaler 已内置 OpenRR；在那里插件不做任何事。
- `Compiler`（标签页中的 `Kernels` 选项）：`auto`（默认）在 D3D12 上为 `aco`，在 Vulkan 上为 `llpc`。`aco` 在 RX 9000
  上运行 TheAutomatic 的 kernel 组，使用离线生成的 ACO 记录（`openrr-amd\shaders-aco` 和 `openrr-amd\aco`）；两个文件夹
  缺一或在 RX 7000 上则回到 `llpc`，标签页会说明原因。`llpc` 运行 OpenRR 0.1.7 的 kernel，由驱动编译。记录在 Linux 上用
  Mesa 生成（`asi\build\mesa`）。无论选哪个，Legacy 都运行这些 LLPC kernel：图像与 ACO 的 Legacy 相同，
  GPU 时间约少 7%。
- 可与 mochizuki 的 `dlssnr-amd.asi` 同时运行。

## 性能与画质

| 模式 | Performance 1080p | Quality 1080p | 与 NVIDIA 自身输出对比（RTX 显卡） |
|---|---|---|---|
| New | 约 2.0 ms | 约 2.9 ms | 显示画面约 60.8 dB |
| Fast（实验性） | 约 1.8 ms | 约 2.75 ms | 显示画面约 55 dB |
| Legacy | 约 2.2 ms | 约 3.27 ms | 显示画面约 63 dB |

在 RX 9070 XT 上于游戏外测得。首次启动时会在后台编译 New 和 Fast 的 kernel，编译完成前画面使用 Legacy。Fast 在运动
中和非常亮的点上帧间变化更大：决定使用前请先观察这些情况。

已在《赛博朋克 2077》、《生化危机：安魂曲》（Resident Evil Requiem）、《霍格沃茨之遗》、《异环》（Neverness to
Everness）（以上为 D3D12）以及《夺宝奇兵：古老之圈》（Vulkan）中测试。

## 工作原理

- **D3D12 游戏**：kernel 运行在游戏自己的设备上，并录制进游戏的命令列表。
- **Vulkan 游戏**：kernel 运行在游戏的 `VkDevice` 上，并录制进其命令缓冲区。
- 网络在启动时于后台线程构建。构建完成前，画面仅做缩放后直接输出。
- **NR**：在 D3D12 游戏中，mochizuki 的 DLSS 5 NR 可以运行在降噪后的画面上；它带来的变化保存在单独的历史中，再叠加到
  显示画面上，因此网络自身的历史保持干净。

### 净室实现（Clean room）

- kernel、权重加载器和运行时都是我们自己的成果。没有打开或使用任何光线重建的 GPL 移植，也没有复制 OptiScaler 的代码。
- 网络的行为是根据在 NVIDIA 硬件上采集的 NVIDIA 运行时数据分析得出的，每个阶段都与这些采集结果对比验证。
- 本仓库及其发布版本中不含任何 NVIDIA 二进制文件、权重或提取出的 kernel。权重从玩家自己电脑上的
  `nvngx_dlssd.dll` 读取。

## 编译

[BUILDING.md](BUILDING.md) 列出所有选项、其他 kernel 集和测试方法。[DEVELOPMENT.md](DEVELOPMENT.md) 讲解代码结构，供想继续开发的人参考（均为英文）。

需要 Visual Studio 2026（MSVC）、CMake 3.24 或更新版本、Python 3，以及 Vulkan SDK（用于 `glslangValidator` 和 `dxc`）。

```
cmake -S gpu -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target runtime_stage
```

完成后 `build\stage\` 中就是要发布的内容：`OpenNrRrRuntime.dll` 和 `opennr-rr\shaders\`。C 接口在
`runtime\include\opennr_rr_api.h`。

RX 7000 的 kernel 来自第二次编译，其 `stage\opennr-rr\shaders\` 作为 `opennr-rr\shaders-gfx11\` 发布：

```
cmake -S gpu -B build-gfx11 -G "Visual Studio 18 2026" -A x64 -DONR_GFX11=ON -DONR_SPLIT_C=128
cmake --build build-gfx11 --config Release --target runtime_stage
```

插件及其文件夹（`build-asi\stage-asi\`）；ACO kernel 组需另行编译并加上 `-DONR_ACO_SET=ON`，其
`stage\opennr-rr\shaders\` 作为 `shaders-aco` 发布。RX 9000 在 D3D12 上的默认 kernel 就是这一组，因此发布包在 `shaders`
旁边带上 `shaders-aco` 及其记录 `aco\gfx1200\` 和 `aco\gfx1201\`：

```
cmake -S gpu -B build-asi -G "Visual Studio 18 2026" -A x64 -DONR_ASI=ON
cmake --build build-asi --config Release --target asi_stage
```

Linux（RADV，RX 9000）使用同一组 kernel，另用 `-DONR_RADV=ON` 构建一次，其 `stage\opennr-rr\shaders\` 作为 `shaders-radv`
发布：不需要记录，由 RADV 编译 SPIR-V。没有该文件夹时，Linux 使用 `shaders`。

| 路径 | 内容 |
|---|---|
| `gpu\` | kernel（GLSL 计算着色器）、引擎、权重加载器和测试工具 |
| `runtime\` | `OpenNrRrRuntime.dll`、其 C 接口以及 D3D12 和 Vulkan 验证程序 |
| `asi\` | OptiScaler 插件 `openrr-amd.asi` |

## 已知限制

- 只接受 `nvngx_dlssd.dll` 310.7.128、310.9.0、310.9.1 或 310.9.16；其他版本时游戏保持使用 FSR-RR。
- 在 OpenRR 画面上运行 NR 暂不支持 Vulkan 游戏。
- FP8 仅支持 RX 9000。
- Linux：只测试过 RX 9070 XT。
- 镜头移动时玻璃和反射上的噪点（《生化危机：安魂曲》）来自预设 F 本身：NVIDIA 显卡使用该预设时也会出现。
- 不支持《毁灭战士：黑暗时代》（DOOM: The Dark Ages）：它的菜单在 AMD 显卡上隐藏了 DLSS。

## 相关项目

- [OpenSR](https://github.com/OpenNeuralRendering/OpenSR)：在 AMD 上运行 DLSS Super Resolution（超分辨率）。
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG)：在 AMD 上运行 DLSS Frame Generation（帧生成）。
- [OpenNR 的 OptiScaler 分支](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) 和
  [OpenNR 安装器](https://github.com/zmodelerlover/OpenNR-Installer/releases)。

## 致谢

- TheAutomatic：OptiScaler 插件、按 command list 管理的生命周期和 ACO kernel 组（来自他的 OpenRR-ASI 分支），内存、启动和
  DRS 预分配方面的工作（pull request #1），以及用于将 OpenRR 与 NVIDIA 运行时对比的
  RR_Contrast 参考输入。0.2.1 还包含来自他的 [OtterRR](https://github.com/TheAutomatic/OtterRR) 的修复。
- mochizuki0323（[DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)）：运行在 OpenRR 画面上的 DLSS 5 NR。

## 许可证

Copyright (c) 2026 Matheus Ferreira de Souza。

从 0.1.7 之后的版本起，OpenRR 是自由软件，采用 GNU 通用公共许可证第 3 版或（由你选择）任何更新的版本
（GPL-3.0-or-later）。完整文本见 [`LICENSE`](LICENSE)。第三方部分保留各自的许可证，列于
[`THIRD_PARTY.md`](THIRD_PARTY.md)。

mochizuki0323 与 TheAutomatic 也可以按 MIT 许可证使用本代码：见 [`MIT-PERMISSION.md`](MIT-PERMISSION.md)。

OpenRR 0.1.0 至 0.1.7 以 MIT 许可证发布，并继续适用 MIT 许可证。

NVIDIA、DLSS 及 DLSS 模型归 NVIDIA 所有。本项目与 NVIDIA 和 AMD 均无关联。
