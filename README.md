# Pd13 Wulff 构造概念演示

这个 demo 用同一个 fcc Pd 晶格直观展示：放置不同晶面、取 Wulff 半空间交集、逐步移除包络外原子，最后得到 13 原子的 fcc 参考构型。

> 这是教学示意，不是 DFT 表面能计算、结构弛豫或 Pd13 基态预测。程序中的归一化表面能 `1.00 / 1.10 / 1.30` 只用于呈现 `γ111 < γ100 < γ110` 时的几何关系。

## 安装

当前项目已经创建本地虚拟环境 `.venv`。重新安装时可在 PowerShell 中执行：

```powershell
cd "D:\学习\Codex_workspace\Codex-Pd"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 运行交互演示

```powershell
.\.venv\Scripts\python.exe .\pd13_wulff_demo.py
```

窗口支持鼠标旋转和缩放，并提供“上一步、播放/暂停、下一步、重置视角”按钮。

## 导出 GIF

```powershell
.\.venv\Scripts\python.exe .\pd13_wulff_demo.py --save-gif .\output\pd13-wulff-demo.gif --no-show
```

GIF 使用 Pillow 生成，不需要 FFmpeg。

## 科学含义与限制

- Wulff 构造最小化固定体积下的总表面能 `Σ γᵢAᵢ`，不是简单让 `(111)` 面的数量最多。
- ASE 的 `size=13` 是目标原子数，通常还需要结合 `rounding` 检查实际返回值；程序会在控制台和界面中显示实际值。
- 13 原子尺度上，一个“晶面”只有几个原子。真实 Pd13 可能因电子结构、自旋、吸附物或载体而采用非 fcc 构型，需要后续量化计算与结构优化验证。
