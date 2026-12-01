# comfyui-AICG3D-enhance

> 基于 [JGRFW/comfyui-AICG3D](https://github.com/JGRFW/comfyui-AICG3D) **v1.1.31** 的个人增强分支，当前版本 **v1.1.32**。
>
> **非官方修改版**：与上游作者无关，未获其背书。

本 README 只记录本分支相对上游的改动。上游的完整功能、安装方式与版本更新，请以
[官方仓库](https://github.com/JGRFW/comfyui-AICG3D) 为准。

---

## 新增功能

### 1. RelayVSR 分窗视频放大（独立节点 + 工作流）

新增独立节点 **`AICG3D RelayVSR 分窗视频放大`**（节点类型 `AICG3D_H3RelayVSRUpscale`），只做整片
RelayVSR 放大：按内存预算把整条视频切成带重叠的时间窗口，逐窗放大后拼接，最后封装原始音轨。
内存占用只跟窗口大小有关，与片长无关；片长再长也不会因为一次性解码整条视频而撑爆内存。

配套新增 [工作流 23](workflows/23.AICG3D-RelayVSR%20视频放大独立工作流.json)：

```text
LoadVideo ── VIDEO ──▶ AICG3D RelayVSR 分窗视频放大 ──▶ 保存/预览
```

- 工作流只使用 ComfyUI 核心节点与本插件节点，不依赖 rgthree；也不再带上游示例里的
  `TE_MAN` 对比节点和本机临时素材。
- 结果保存在 `output/video/RelayVSR_Upscale_*.mp4`，节点同时输出 `saved_file` 与
  `upscale_report`。
- 工作流里的模型名是 Windows 路径；Linux/macOS 或文件名不同时，在节点下拉框里重新选择即可。

节点参数：

| 参数 | 说明 |
|---|---|
| `relay_vsr_model` | RelayVSR 放大模型，放在 `models/diffusion_models/RelayVSR/`。倍数写在权重里：x2 / x4。 |
| `relay_vsr_vae` | Flash 解码 VAE，放在 `models/vae/RelayVSR/`。与模型倍数不符时会自动换成同倍数的那一个。 |
| `relay_vsr_detail` | 模型细节叠加比例，默认 `0`（纯双三次放大）；`1.0` = 完整模型细节。需要更锐时调高，画面发噪就留在 `0.25~0.5`。 |
| `window_memory_mb` | 单个窗口允许占用的内存（MB），节点按它反推窗口帧数。 |
| `window_overlap_frames` | 相邻窗口共享的上下文帧数，默认 `30`（每侧 15 帧，正好覆盖 RelayVSR 每 15 帧一个关键帧的间隔）。 |
| `lock_source_exposure` | 把每窗亮度锁回原片，减少窗口之间的曝光跳变；画面发灰可关。 |

### 2. 按内存预算自动分窗

- 新增 `window_memory_mb`：`0` 表示按当前可用内存自动估算；非 0 时按指定预算收紧窗口。
- 窗口大小会同时考虑源分辨率和最终输出分辨率（二采放大、目标尺寸、RelayVSR 倍数都计入），
  不再只按源帧估算。
- 预算不够时打印实际收紧后的帧数；连最小窗口都放不下时给出明确警告，而不是静默 OOM。
- 最小窗口从 39 帧提高到 45 帧，避免窗口太短时 RelayVSR 关键帧上下文不足。
- 默认窗口重叠从 24 提高到 30 帧（每侧 15 帧）；窗口太小时会自动缩小重叠。

### 3. 「最终合成 · 高清成片」也按窗口处理

「最终合成 · 高清成片」先按段落顺序拼成整片，再把整片高清阶段（H3 二采、SeedVR2 / RTX VSR / VOSR2
修复、RelayVSR 放大）统一交给同一套时间窗口引擎：

- 每窗按 `max_window_frames` 上限和 `window_memory_mb` 内存预算决定实际帧数，前后窗口保留
  `window_overlap_frames` 的共享上下文帧；
- 每窗只保留中段输出，逐窗写盘后按顺序拼接，最后封装原始音轨；
- 内存只跟单窗大小有关，与片长无关；「成片高清二采放大」和独立
  「RelayVSR 分窗视频放大」用的是同一套分窗逻辑；
- 运行报告会打印时间窗口数与实际内存预算；窗口参数在开启 H3 二采、修复或 RelayVSR
  任一项后显示在节点上。

> 说明：节点仍然会先把整条段落链合成成片（逐段解码、逐段写进同一个编码器），然后高清阶段
> 再按窗口读取这条成片；不会把整片一次性读进内存。

### 4. 分段抽卡：`抽卡此段` + `抽卡并接续`

- 原「抽卡时段」按钮更名为 **「抽卡此段」**，只重抽当前段。
- 新增 **「抽卡并接续」**：从当前段一路重抽到最后一段；在最后一段点击时只抽这一段。
  - 点击后会定向打断正在跑的那一轮，并等待服务端队列真正空闲后再提交，避免新任务排在整条链后面。
  - 会话会跟着执行进度在段落节点之间迁移，按钮标题和「停止抽卡」始终指向正在跑的那一段。
  - 整条链在跑时，「抽卡此段」自动压灰；抽卡自己提交的任务不会被误判成「整链在跑」。
  - 队列清空广播、`/queue` 查询和 prompt id 三重兜底，刷新页面或漏收事件也不会把按钮永久压灰。

如果你对某一段生成的视频不满意，**不用等整条链跑完再回来抽**：直接在该段点「抽卡并接续」，
它会从这一段重新抽并一路跑完后面所有段落，真正实现无限抽卡；点的是最后一段时只重抽最后一段。

### 5. 一键回填提示词

分段提示词解析节点新增 **「一键回填提示词」**，是「一键填入全部视频段落」的逆向操作：

- 按段落顺序把每个「视频段落」里的提示词合回文本框；
- 自动去掉每段开头拼接的全局提示词，只保留分段正文；
- 同时还原 `【第N段｜X秒】` 段标题和秒数；
- 空段落自动跳过并提示。

### 6. 分段预览持久化

- 后端在段落输出里增加 `persistent_view`（`/view` 引用），分段视频文件留在 `output` 里。
- 前端把该引用记进节点属性，重新打开工作流时自动把已经跑好的段落挂回预览卡片，
  不再依赖会被启动清理的 `temp` 副本。
- 同时记录「本次进程里跑过哪些段落」，单段抽卡 / 接续抽卡只有在上一段确实有进程内缓存时才走缓存，
  刚重启时仍按真实连线执行，避免读不到缓存却假装接上。

### 7. 台词标签自动修复

- 打开工作流时自动把历史稿里的 `<d><d>台词</d></d>` 合并成一对标签；
- 编辑器内和序列化时清掉台词块内部残留的 `<d>` / `</d>`；
- 避免「编辑器里看起来正常、抽卡时模型却收到嵌套标签」的隐形错位。

### 8. 旧工作流参数迁移

- 旧存档没有 `window_memory_mb` 时，按旧字段顺序自动重排，不会把 `max_window_frames` 的值
  错写进 `sample_preview`。
- 旧存档里恰好等于旧默认 `24` 的窗口重叠，自动升级为当前默认 `30`。
- 分窗参数在 H3 二采、修复或 RelayVSR 任一开启时显示，不再要求先展开「高级设置」。

---

## 修复

- **RelayVSR 模型 / VAE 倍数不匹配不再直接报错**：自动换成与模型同倍数的 Flash VAE；
  没有对应倍数的 VAE 时才给出明确错误。
- **成片二采不再继承「智能短剧台」上的外部采样器 / SIGMAS**：整片二采使用本节点的采样器、
  调度器、步数和降噪；`MiniMaxH3FinalSequence` 也不再携带 `sampler` / `sigmas` 字段。
- **纯 RelayVSR 放大不再强制要求 H3 加载器**：只有开启整片二采时才校验 `h3_bundle`，
  独立 RelayVSR 工作流可以只接 `VIDEO`。
- **Windows 客户端断开不再刷右键 traceback**：浏览器换 `<video>` 地址、中止请求、关标签页时，
  aiohttp Proactor 抛出的 `ConnectionResetError` / `ConnectionAbortedError` 不再被当成未处理异常
  打印整段堆栈；其他异常仍原样上报。
- **全局提示词只有数字 / 符号时不再拼进每段**：这类值不可能是约束，会被清空并提示，
  避免「6」之类的误粘内容变成每段开头的台词。
- **分窗保留帧原地搬移**：把保留帧搬回缓冲区开头再切片，少分配一份窗口大小的张量，
  降低峰值内存。
- **细节强度默认值改为 `0`**：默认输出纯双三次放大，不叠加 RelayVSR 模型细节；
  需要模型细节时手动调高到 `0.75~1.0`。原 `0.5` 是半强度，现在把「纯放大」和
  「完整模型细节」两端明确出来，默认取干净的一端。

---

## 改动文件

| 文件 | 改动 |
|---|---|
| [aicg3d/routes.py](aicg3d/routes.py) | 静默客户端断开时的 `ConnectionResetError` / `ConnectionAbortedError` traceback |
| [aicg3d_h3easy/nodes.py](aicg3d_h3easy/nodes.py) | 段落输出增加 `persistent_view`；抽卡提示文案更新 |
| [aicg3d_h3easy/relay_vsr.py](aicg3d_h3easy/relay_vsr.py) | 按倍数查找模型 / VAE；VAE 与模型不匹配时自动切换 |
| [aicg3d_h3easy/final_upscale.py](aicg3d_h3easy/final_upscale.py) | 新 RelayVSR 独立节点；内存预算分窗；最小窗口 / 重叠默认值；原地搬移；纯放大不要求 H3；高清报告增加窗口预算 |
| [aicg3d_h3easy/final_sequence_packed.py](aicg3d_h3easy/final_sequence_packed.py) | 成片数据不再携带外部 `sampler` / `sigmas`；「最终合成 · 高清成片」显式接收并传递窗口预算 / 最大帧数 / 重叠帧 |
| [web/aicg3d_prompt_split.js](web/aicg3d_prompt_split.js) | 一键回填；全局提示词过滤；提示信息回显 |
| [web/minimax_h3_easy_ui_v4.js](web/minimax_h3_easy_ui_v4.js) | 抽卡此段 / 接续抽卡；预览持久化；台词标签修复；分窗参数迁移，并在二采 / 修复 / RelayVSR 开启时显示 |
| [workflows/23.AICG3D-RelayVSR 视频放大独立工作流.json](workflows/23.AICG3D-RelayVSR%20视频放大独立工作流.json) | 新增独立 RelayVSR 放大工作流 |

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/badwoo/comfyui-AICG3D-enhance.git
```

重启 ComfyUI，浏览器执行 `Ctrl+F5`。核心包保持零强制依赖；角色音色、提示词远程优化和
FFmpeg 合成等扩展功能按上游说明安装 `requirements-optional.txt`。

### RelayVSR 模型

工作流 23 默认使用 x2 LightX2V 这一对（放在 ComfyUI 模型目录下）：

```text
ComfyUI/models/diffusion_models/RelayVSR/relayvsr_x2_lightx2v_int8_convrot.safetensors
ComfyUI/models/vae/RelayVSR/relayvsr_flash_vae_x2_fp32.safetensors
```

x2 是官方为「视频生成之后的放大」重训的一对，优先使用；x4 是通用权重，输出 4 倍，
更吃内存，`window_memory_mb` 太小时会提示调大或换回 x2。

---

## 兼容性

- **不要与上游 `JGRFW/comfyui-AICG3D` 同时安装**：本分支保留上游的 `AICG3D_H3*` 节点 ID，
  两个文件夹同时存在会导致同名节点互相覆盖。迁移时先移除上游文件夹，工作流节点 ID 不变。
- 本分支基于上游 **v1.1.31**；上游之后的新改动未合并。
- 模型权重不随仓库分发；RelayVSR / MiniMax H3 / Spark-TTS 权重需自行准备。
- 工作流 23 的模型名是 Windows 风格路径；跨平台或文件名不同时，在节点里重新选择。

---

## 许可

- 本分支代码按 **GPL-3.0-or-later** 发布，全文见 [LICENSE](LICENSE)。
- 第三方组件与许可证原文见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和
  [third_party/](third_party/)；MIT / Apache-2.0 部分的版权与许可声明保持原样。
- `skills/`、`prompt_guides/` 中的 MiniMax 官方提示词内容按 **MiniMax H3 Community License**
  独立分区，不适用 GPL；该许可带地域与用途限制（适用地域不含欧盟、英国、韩国、美国），
  使用前请阅读 [third_party/LICENSE-MiniMax-H3-Community.txt](third_party/LICENSE-MiniMax-H3-Community.txt)。
- 本仓库不包含上游曾收集、未取得授权的社区提示词模板库 `prompt_presets/`。

---

## 上游与致谢

- 上游：[JGRFW/comfyui-AICG3D](https://github.com/JGRFW/comfyui-AICG3D)
- 上游整合的三个基础项目：
  - [nkxx188/ComfyUI-MiniMaxH3-Easy](https://github.com/nkxx188/ComfyUI-MiniMaxH3-Easy)（MIT）
  - [goohai/Goohai-MiniMax-H3_Integration](https://github.com/goohai/Goohai-MiniMax-H3_Integration)（GPL-3.0-or-later）
  - Spark-TTS / ComfyUI_SparkTTS（Apache-2.0）

感谢上游作者与上述项目作者的开放工作。
