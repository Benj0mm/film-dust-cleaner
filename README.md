# 底片除尘 · Film Dust Cleaner

> 上游项目：[filmdust/film-dust-cleaner（Gitee）](https://gitee.com/filmdust/film-dust-cleaner)。本仓库从该项目导入，原作者与贡献者见提交历史。

一个本地运行的胶片扫描件清理工具：检测并修复灰尘、污渍、划痕和局部污点，尽可能保留原始清晰度。

**只改写需要修复的像素**，不做全图降噪、模糊、缩放或锐化。图片不上传，完全在本机处理。

![污点修复](sample/dust_spot_gui.png)

![除尘对比](sample/dust_comparison.png)

---

## 功能

- **自动除尘**：多尺度 DoG、Hessian 形状、结构张量、强边缘保护，只修蒙版内像素。
- **手动划线修复**：橙色引导线，±10 px 内搜索 top-hat / black-hat 脊线，自动定走向和端点。
- **污点修复画笔**：蓝色绝对蒙版，类似 Photoshop 的污点修复体验；优先使用 LaMa 预训练模型，失败或缺权重时回退 OpenCV NS + 纹理。
- **临时覆盖保护层**：手动划线/污点可以临时覆盖绿色保护区域，但不永久删除保护层。
- **局部保护**：绿色画笔/橡皮擦，保护人脸、文字、边缘和重要纹理。
- **16-bit / 8-bit**：保持输入位深；蒙版外像素不改。
- **GPU 可选**：CUDA 可用时把重计算放到 GPU；没有 CUDA 自动回退 CPU。

---

## 快速开始

### Windows，没有 NVIDIA GPU

1. 安装 **Python 3.10–3.13**，安装时勾选 `Add Python to PATH`。
2. 双击 `setup.bat`。
3. 双击 `run_dust.bat`。

### Windows，有 NVIDIA GPU

RTX 50 系：

```bat
setup_gpu.bat cu128
run_dust.bat
```

RTX 40 / 30 / 20 系可按驱动情况选择：

```bat
setup_gpu.bat cu124
setup_gpu.bat cu121
```

不确定时先运行 `setup.bat` 用 CPU 版本，程序仍可正常使用。

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python film_dust.py
```

或：

```bash
chmod +x setup.sh run_dust.sh
./setup.sh
./run_dust.sh
```

更详细的安装、显卡兼容和故障排查见 **[INSTALL.md](INSTALL.md)**。

---

## LaMa 模型（可选）

`models/big-lama.pt` 不随仓库分发，约 205 MB，有独立的上游许可证。

下载：

```bash
python download_lama.py
```

- 有模型：污点修复默认使用 LaMa。
- 没有模型：自动使用 OpenCV `INPAINT_NS` + 高频纹理回退。
- 首次加载 LaMa 需要几秒到十几秒，之后进程内复用。

---

## 使用

打开图片后：

| 操作 | 说明 |
|---|---|
| `空格` | 原图 / 成片对比 |
| `M` | 显示红色灰尘蒙版 |
| `B` | 绿色保护画笔 |
| `E` | 保护橡皮擦 |
| `S` | 橙色划线修复 |
| `H` | 蓝色污点修复 |
| `V` | 浏览 / 平移 |
| `Ctrl+Z` | 撤销保护 |
| `Ctrl+Shift+Z` | 撤销划线 |
| `Ctrl+Shift+H` | 撤销污点 |
| 右键拖动 | 任何时候平移 |
| 滚轮 | 缩放 |

保存时按**全分辨率**重新分析/重新修复，不是放大预览。

### 临时覆盖保护层

“手动划线修复”和“污点修复”卡片里的：

```text
[ ] 本笔覆盖绿色保护层
```

默认关闭。

- 关闭：绿色区域绝对不变。
- 打开：只允许橙色/蓝色笔划蒙版覆盖的区域修改绿色区域，边缘软过渡。
- 绿色保护层不会被永久删除，自动除尘仍然保护它。

---

## GPU 兼容性

程序本身不绑定 50 系。当前测试环境是 RTX 5070 Laptop + CUDA 12.8：

```text
torch 2.9.1+cu128
torch.cuda.get_arch_list():
sm_70, sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
```

| 硬件 | 建议 |
|---|---|
| RTX 50 系 | `setup_gpu.bat cu128` |
| RTX 40 系 | `cu128` 或 `cu124`，建议实测 |
| RTX 30 系 | `cu128` / `cu124` |
| RTX 20 / GTX 16 系 | `cu124` / `cu121` |
| GTX 10 系及更老 | 当前 cu128 轮子不含 sm_61/sm_52；用 CPU，或安装旧版 PyTorch CUDA 轮子 |
| AMD / Intel / Apple | 当前走 CPU；功能可用，LaMa 较慢 |
| 纯 CPU | 全部功能可用；大图分析和 LaMa 会慢，建议 NS 引擎 |

LaMa 只处理局部 ROI，不是必须 8 GB 显存；小污点通常 2–4 GB 显存即可。大 ROI 会受 1024 边长限制。

---

## 隐私

- 所有处理都在本地完成。
- 程序不包含上传、遥测或云 API。
- 唯一的网络请求是显式运行 `download_lama.py` 下载模型。

---

## 已知限制

- 大面积移除/深划伤可能产生重复纹理，建议分多次修。
- 文字、眼睛、强边缘处先用绿色保护画笔挡住。
- 16-bit ICC 配置文件可能不会写入 TIFF/PNG；对色彩管理有严格要求时请在扫描软件中先转好。
- 自动检测不是万能的；极小颗粒和与胶片颗粒同尺寸的点会被有意跳过。

---

## 项目结构

```text
film_dust.py            主程序（GUI + CLI + 批量）
download_lama.py        LaMa 权重下载
models/                 模型放置目录（权重不提交）
sample/                 合成样张与界面截图
test_film_dust.py       自检
setup.bat               Windows CPU 安装
setup_gpu.bat           Windows CUDA 安装
setup.sh                Linux/macOS 安装
run_dust.bat            Windows 启动
run_dust.sh             Linux/macOS 启动
INSTALL.md              安装与兼容性说明
LICENSE                 MIT
NOTICE                  第三方组件与模型说明
```

---

## 许可证

代码使用 **MIT License**。第三方组件和模型权重有各自许可证，见 [NOTICE](NOTICE)。

本项目不隶属于 Adobe。“Photoshop”仅用于描述类似的交互方式。
