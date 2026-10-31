# 安装说明

本项目是 **Python 源码版**，推荐用 Python 虚拟环境安装。  
所有图片都在本机处理，不会上传。

---

## 1. 系统要求

- Windows 10/11、Linux 或 macOS
- Python **3.10–3.13**（当前主要在 3.13 上测试）
- 建议 8 GB 内存；24 MP 扫描件建议 16 GB
- 可选：NVIDIA GPU + 对应驱动
- 可选：约 205 MB 磁盘空间放 LaMa 权重

不需要管理员权限。

---

## 2. Windows：CPU 安装

适合没有 NVIDIA GPU，或暂时不想配置 CUDA 的用户。

1. 安装 Python 3.10–3.13：
   - 从 <https://www.python.org/downloads/windows/> 下载；
   - 安装时勾选 **Add Python to PATH**。
2. 解压本项目。
3. 双击：

```text
setup.bat
```

它会：

- 创建 `.venv`；
- 安装 `numpy / opencv-python / Pillow`；
- 安装 CPU 版 PyTorch（用于 LaMa；如果失败，NS 引擎仍可用）。

4. 双击：

```text
run_dust.bat
```

启动程序。

### 可选：下载 LaMa

```bat
.venv\Scripts\python download_lama.py
```

不下载也可以使用“污点修复”的 **NS + 纹理**引擎。

---

## 3. Windows：NVIDIA GPU 安装

### 3.1 先确认显卡和驱动

打开 PowerShell：

```powershell
nvidia-smi
```

能看到显卡型号和 CUDA Version 即可。

### 3.2 选择 CUDA 版本

| 显卡 | 建议命令 |
|---|---|
| RTX 50 系 | `setup_gpu.bat cu128` |
| RTX 40 系 | `setup_gpu.bat cu128` 或 `setup_gpu.bat cu124` |
| RTX 30 系 | `setup_gpu.bat cu128` 或 `cu124` |
| RTX 20 / GTX 16 系 | `setup_gpu.bat cu124` 或 `cu121` |
| GTX 10 系及更老 | 当前 cu128 轮子不含 sm_61/sm_52；建议 CPU，或自行安装旧版 PyTorch CUDA 轮子 |
| AMD / Intel / Apple | 使用 CPU 安装 |

> 提示：`cu128` 是当前主推版本。`cu124` / `cu121` 是备用通道；如果该索引已经没有当前最新版 PyTorch 轮子，pip 会失败，需要手动安装对应旧版 `torch`，或者改用 CPU。


执行例如：

```bat
setup_gpu.bat cu128
```

脚本会创建 `.venv`、安装基础依赖和对应 CUDA 版 PyTorch，并验证：

```text
torch 2.x.x+cu128
CUDA True
NVIDIA GeForce ...
```

然后：

```bat
run_dust.bat
```

### 3.3 手动安装（可选）

```bat
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

---

## 4. Linux 安装

### CPU

```bash
sudo apt install python3 python3-venv python3-tk   # Debian/Ubuntu
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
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

### NVIDIA GPU

把最后一条 PyTorch 安装换成：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

验证：

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

---

## 5. macOS 安装

建议使用 python.org 的 Python（自带 Tk），或通过 Homebrew 安装带 Tk 的 Python。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python film_dust.py
```

macOS 当前走 CPU。LaMa 较慢时，污点引擎选择 **NS+纹理**。

---

## 6. LaMa 模型

权重不随仓库分发：

```bash
python download_lama.py
```

文件位置：

```text
models/big-lama.pt
```

校验：

```text
大小：205,803,670 bytes
SHA256：7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c
```

如果下载失败：

- 程序仍可用 NS 引擎；
- 或手动下载到 `models/big-lama.pt`；
- 也可以设置环境变量：

```bat
set LAMA_MODEL=D:\models\big-lama.pt
```

```bash
export LAMA_MODEL=/path/to/big-lama.pt
```

---

## 7. 验证安装

```bash
python -c "import numpy, cv2, PIL; print('base ok')"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python test_film_dust.py
```

`test_film_dust.py` 不需要 LaMa 权重，会用 NS 路径测试污点修复。

---

## 8. 常见问题

### `No module named cv2` / `No module named numpy`

没有使用虚拟环境，或没有执行安装：

```bat
setup.bat
```

或：

```bash
pip install -r requirements.txt
```

### `torch.cuda.is_available()` 是 False

可能原因：

1. 安装的是 CPU 版 torch；
2. 驱动太旧；
3. 显卡架构不包含在当前 PyTorch 轮子里；
4. 在错误的 Python 环境里验证。

重新安装：

```bat
.venv\Scripts\python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

然后：

```bat
.venv\Scripts\python -c "import torch; print(torch.cuda.get_arch_list())"
```

如果列表中没有你的架构（例如 GTX 10 系的 `sm_61`），请用 CPU，或安装支持该架构的旧版 CUDA 轮子。

### `CUDA out of memory`

- 减小污点画笔；
- 分多次修；
- 或把污点引擎改为 **NS+纹理**。

### Linux 下 Tkinter 报错

Debian/Ubuntu：

```bash
sudo apt install python3-tk
```

### LaMa 首次使用很慢

首次要加载 TorchScript 模型并预热 CUDA，通常需要十几秒；之后同一进程会复用。  
没有耐心时用 NS 引擎，或不要下载模型。

### 模型下载失败

- 程序仍可运行；
- 手动从 Hugging Face / hf-mirror 下载；
- 确保文件名为 `models/big-lama.pt`；
- 校验 SHA256。

### 程序界面很小 / 高 DPI 模糊

这是 Tkinter 在高 DPI 下的表现。可以在 Windows 兼容性设置里调整缩放，或使用 100% 缩放测试。

---

## 9. GPU 兼容性说明

当前测试环境：

```text
torch 2.9.1+cu128
torch.version.cuda = 12.8
torch.cuda.get_arch_list() = sm_70, sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
```

- RTX 50：sm_120，必须 CUDA 12.8+。
- RTX 40：sm_89 未显式列出，通常可由 sm_86/PTX 路径运行；如报错请换 cu124 或 CPU。
- RTX 30/20、GTX 16：sm_86/sm_75，通常可用。
- GTX 10 及更老：当前 cu128 轮子不支持，使用 CPU 或旧版 CUDA 轮子。
- AMD/Intel/Apple：当前没有 CUDA 路径，回退 CPU。

---

## 10. 隐私

- 不包含上传代码；
- 不包含遥测；
- 不访问网络，除非你运行 `download_lama.py`。
