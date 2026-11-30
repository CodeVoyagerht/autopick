# autopick 模块接口契约（开发期唯一依据）

> 本文件由 Lead 维护。所有 worker 实现必须严格遵守这里的函数签名与返回字段。
> 项目根：`C:\Users\life2\Documents\deepseek-harness\default-workspace\autopick`
> 包目录：`autopick/autopick/`（即 `python -m autopick` 可运行）

## 一、通用铁律

1. **零第三方依赖**：只允许标准库 + `numpy` + `Pillow`。不准引入 cv2 / scipy / torch / requests / pytest。
   - HTTP 调用一律用标准库 `urllib.request`。
2. **Python 解释器**（唯一可用运行时，实测带 numpy 2.3.5 / Pillow 12.3.0）：
   `C:\Users\life2\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`
   在 Git Bash 里写作 `/c/Users/life2/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe`
3. **跨平台**：Windows 路径要能处理（用 os.path / pathlib，不硬编码 `/`），文件读写一律 `encoding="utf-8"`、`newline=""`（CSV）。
4. **不联网**：默认离线；只有 `ai.py` 在显式启用 provider 时才联网。
5. **失败不抛给用户**：分析单张图失败要返回带 `error` 的结果，不能中断整批。
6. 所有公开函数写中文 docstring，说明「返回字段含义」。代码风格与已有文件保持一致（类型注解 `from __future__ import annotations`）。
7. **不要修改不属于你作用域的文件**（见文末分工表）；需要改公共接口先在群里说。

## 二、共享数据模型（autopick/models.py，Lead 已写好）

```python
@dataclass
class ImageRecord:
    path, rel, name, size, mtime, width, height, fmt, time_ts, exif_date, error
    tech, aesthetic, ai, phash, fingerprint, scores, final_score, grade, rank, verdict,
    reasons, duplicate_of, group_id, raw_path
```
- `width/height` 是 EXIF 转正后的**原始视觉尺寸**（不是分析用缩略图的尺寸）。
  注意 `PIL.Image.draft()` 会把 `im.size` 改写成降采样后的值，必须在那之前取原始尺寸，
  否则 5000×5000 会被记成 1250×1250，分辨率评分（`quality.py` 用 `width*height`）跟着错。
- `raw_path`：RAW+JPG 同名配对时，记录在用 JPG 评分，这里存同一次拍摄的 RAW 原件路径；
  独立 RAW（没有配对 JPG）记 `fmt="RAW:<标签>"`、`raw_path=None`。
- 解码统一走 `util.load_image`：EXIF 转正 → 8-bit RGB → 长边缩到 `analyze_max_side`。
  16-bit / 32-bit / 浮点图（`I;16`、`I`、`F`）先按位深归一化到 8-bit 灰度再转 RGB——
  直接 `convert("RGB")` 会把 >255 的值截断成纯白（实测 16-bit PNG 会整张变白）。
- **RAW 解码**：`load_image` 遇到 `raw.RAW_EXTS` 里的扩展名走 `raw.extract_preview()`，
  从文件里切内嵌 JPEG 预览（跳过短边 <480 的相机缩略图），`fmt="RAW:CR3"` 这种；
  切不到时抛 `ValueError`（analyze 把它记成 error，不崩整批）。
  内嵌预览是相机生成的 8-bit JPEG，可能带机内风格、大光比时可能已过曝——挑图够用。
- **扫描配对**：`scan_directory` 默认把同目录同名（大小写不敏感）的 RAW 与 JPG 合并成一条记录
  （`cfg.raw_pair=True`），用 JPG 评分、RAW 挂到 `raw_path`；`--no-raw-pair` 关闭。
- **格式筛选**：`cfg.only_fmt` 为 `None` / `"raw"` / `"jpg"`，在 `scan_directory` 的 stat 循环里
  直接跳过不符合的扩展名（`scan._only_fmt_ok`）。`"raw"` 时只剩 RAW、自然不触发配对；
  `"jpg"` 只认 `.jpg/.jpeg`。CLI 用互斥的 `--only-raw` / `--only-jpg` 映射；JSON 配置里的坏值
  由 `config._validate` 在扫描前拒绝。
- `verdict` 取值：`candidate` / `selected` / `rejected` / `duplicate` / `error`。
- 各 analyzer 只负责往自己的字段里写，不碰别人的字段。

## 三、模块接口（严格照此实现）

### 1) `quality.py`（worker A）

```python
def analyze(record: ImageRecord, img: "PIL.Image.Image", cfg: Config) -> dict:
    """技术质量评分。img 是 EXIF 转正、RGB、长边<=cfg.analyze_max_side 的图。"""

def analyze_path(path: str, cfg: Config) -> dict:
    """便捷入口：内部用 util.load_image 解码再调 analyze。"""
```

返回 dict **必须**包含（全部 float，范围 0-100）：
- `sharpness`：清晰度分（Laplacian 方差 → 归一化；**必须先统一缩放到短边 512 再算**，保证跨分辨率可比）。方差 6 以下视为明显糊（0 分），700 以上视为清晰（100 分），中间按 log10 线性插值。注意 `_log_map(var, lo, hi)` 的 lo/hi 传的是**方差本身**，不是 log10 值。噪声明显且残差基本是噪声时按 `1 - 0.10*(sigma-2)` 打折（最低 0.40），避免高 ISO 噪点图被算成超清晰。
- `exposure`：曝光分（过曝/欠曝比例 + 平均亮度偏离惩罚；暗端按「是否有亮部」减免——99% 分位亮度 >120 视为刻意压暗的夜景/低调照，惩罚最多减 75%；纯欠曝没有亮部仍重罚）
- `resolution`：分辨率分（像素数对数映射）
- `contrast`：对比度分（灰度 RMS）
- `noise`：干净度分（高频残差越小越高）。残差 = 1/4 降采样再双线性放大后的差值；再看残差的空间自相关——随机噪声相邻不相关（|corr|≈0.2），周期性纹理沿纹理方向强相关（|corr|→1）。corr >0.30 开始把残差从噪声里剔除、>0.60 完全不算噪声（否则百叶窗/栅栏/草地会被冤枉成噪点）。
- `tech_score`：以上加权总分
- `detail`(dict)：原始指标，至少含 `laplacian_var`, `mean_luma`, `over_ratio`(>250 占比), `under_ratio`(<5 占比), `width`, `height`, `pixels`, `scale`（实际计算分辨率长边）, `noise_sigma`（结构校正后）, `noise_sigma_raw`（原始残差）, `sharpness_noise_factor`（锐度噪声打折系数）
- 已知边界：清晰度依赖画面细节密度——大面积平滑的场景（无云的天空、纯色背景人像）即使完全合焦也偏低；"每像素完全随机"的细碎点（真·高频噪声质感）仍会被判成噪声，这是有意的——它和噪点在统计上确实分不开

参考实现思路（可自由优化，但要过测试）：
- Laplacian 用 numpy 3x3 卷积核 `[[0,1,0],[1,-4,1],[0,1,0]]`，方差归一化用 `log10(var)` 映射到 0-100 的单调函数；
- 曝光：`over_ratio>0.15` 或 `under_ratio>0.15` 明显扣分；理想 mean_luma 90-160；
- 分辨率：>=2MP 满分，<0.15MP 很低；
- 噪声：灰度图减去 3x3 中值（用 np.median 或用 5x5 均值近似）后的残差 std，越大扣分。

### 2) `aesthetic.py`（worker A）

```python
def analyze(record: ImageRecord, img: "PIL.Image.Image", cfg: Config) -> dict:
    """审美构图评分（纯启发式，离线）。"""
```

返回 dict **必须**包含（float 0-100）：
- `composition`：构图分。基础是显著性质心到最近三分点/中心的质量（离理想位置 3% 画幅以内不扣分，超出后线性衰减——构图不可能精确到小数点）；若检测到贯穿画面的水平分界线（地平线/海平面，两侧是不同区域），改按线的位置评——落在三分位最好、正中（二分构图）次之、贴边最差；线歪超过 2° 开始打折，15° 打满 0.55 折（更歪不再继续降，避免跳变）
- `saliency`：主体显著性强度分（画面存在明确主体）
- `subject_ratio`：主体占比适宜度分（不要太小/太大）。锚点：0.2% → 50、0.6% → 78、1.5% → 90、4%-30% → 100 —— 环境人像和风光点景（小船/飞鸟/月亮）这类「小主体大场景」不重罚；显著度 ≥ 60 时保底 60 分。
  `subject_pct` 的算法：在**原始分辨率**显著图上取 `norm >= 0.5` 二值化，再用逐行 + 逐列扫描把轮廓围住的内部填满后算面积占比（`aesthetic._fill_holes`）。早期版本在 16×16 网格上直接数格子，均匀大主体内部没有梯度、只剩一圈边，实测占画面 70% 只算出 4-11%；现在实测 50%/70% 主体分别算出 57%/69%（16×16 网格版是 13%/11%）。
- `color`：色彩分（Hasler-Süsstrunk colorfulness + 饱和度）。**黑白照片**（饱和度和色度都趋 0）不按「色彩丰富」评 0 分，改按灰色调评：灰度直方图熵（层次是否丰富）与 1%-99% 分位灰度跨度（有没有明暗对比）各占一半——只看熵会把「大面积均匀背景 + 有对比的主体」判成 0 分（阴天灰调人像、雪地小树、棚拍白底产品、逆光剪影都是一个色调占满画面、熵很低但主体清晰）：熵 < 3 记 0、> 6 记 100；跨度 < 25 记 0、> 150 记 100。彩色低饱和风格饱和度分保留 55% 底线；饱和度 > 0.70 后每 0.1 轻扣 6 分（防 HDR 假色）。
- `contrast`：对比度分（灰度标准差 × 1.8；std≈56 满分 —— 真实照片 std 多在 30-55，早期用 ×1.4 阈值 71 会让正常照片只有 50 分左右）
- `aesthetic_score`：加权总分
- `detail`(dict)：`centroid`([cx,cy] 0-1), `rule_of_thirds_dist`, `colorfulness`, `sat_mean`, `is_mono`（是否判定为黑白照片）, `saliency_entropy`, `subject_pct`, `horizon_tilt`（检测到的地平线倾角度数；0 = 水平或没检测到）

显著性图建议：灰度梯度幅值（np.abs(np.diff(gray,axis))）+ 颜色与全局均值的差异，归一化后高斯平滑（用 PIL ImageFilter.GaussianBlur，半径 ~ 长边/20）。降采样到 `cfg.saliency_grid` 网格算质心更快也更稳。

### 3) `dedupe.py`（worker B）

```python
def compute_hash(img: "PIL.Image.Image", size: int = 8) -> str:
    """dHash：灰度缩到 (size+1, size) 比较相邻像素，返回 size*size 位 hex 字符串。"""

def hamming(h1: str, h2: str) -> int:
    """两个 hex 哈希的汉明距离。"""

def group_records(records: list[ImageRecord], cfg: Config) -> list[list[ImageRecord]]:
    """把相似图分组。规则：
       - hamming(phash) <= cfg.hamming_threshold 视为相似；
       - 若两者都有拍摄时间且时间差 > cfg.dedupe_time_window：仅当 cfg.dedupe_require_time=False
         时仍视为相似（时间仅用于 break 平局），否则不合并；
       - 尺寸比 < 0.5 的不合并（不同图裁剪）；
       - 16x16 灰度指纹二次校验（`_fingerprint_duplicate` / `_fingerprint_same_structure`）：
         ① 排除纯色/低细节图的 dHash 碰撞（白/黑/纯灰 hash 全 0）；
         ② 同图不同曝光/对比度/白平衡：z-score 归一化后结构高度一致（corr >= 0.95 且
            norm_rmse <= 0.30）时，即使 RMSE 超 28、汉明距离超阈值（最多 +8 位）也归为一组；
         ③ 结构相关性很低的不同纹理（随机噪点等）即使 RMSE 很小也不合并；
       - **星型聚类，不是传递闭包**：每个簇只有一个中心（该簇最先出现的成员），新成员
         必须与中心「直接」满足上面的判据才能并入；两个簇合并也要求两个中心直接相似。
         （纯并查集会把 A~B、B~C 串成 A/B/C 一组——实测 800 张互不相同的图被串成两个
         300+ 张的巨型组、只选中 67 张；改成星型后同样的数据是 258 组、选中 258 张。）
         代价：几百张连拍里「A 与 Z 不像」时 Z 不会被并进 A 那一组，会单独留下（宁可多留）。
       - 候选对会跨分段桶重复产出，内部按 (i,j) 去重后再判定（800 张实测 50.4s -> 6.7s）；
       - **严格程度 `cfg.dedupe_mode`（三档）**，只改判重不改评分：
         · "conservative"：汉明阈值收到 4、指纹只认 rmse<=12 且 mean_diff<=12，
           不做「结构兜底」（曝光变体不会合并）；
         · "balanced"（默认）：阈值 8，含曝光变体结构兜底；
         · "aggressive"：阈值放宽 4 位，曝光变体路径的 rmse 硬上限从 120 放宽到 150。
         非法值由 `config._validate` 在扫描前拒绝（DEDUPE_MODES 元组）；
       - 返回的组：长度>=2 的是重复组，长度为 1 的也必须返回（调用方要保留）。
       """

def resolve_duplicates(records, groups, score_attr: str = "final_score") -> int:
    """组内保留 score_attr 最高的一张（平局取清晰度更高/文件更大者），其余：
       verdict='duplicate'，duplicate_of=胜者 path，group_id=组 id。
       返回被标记为 duplicate 的张数。"""
```

`group_records` 不负责写 phash —— phash 由调用方在分析阶段填好（cli 会调 `compute_hash`）。若 `record.phash is None`，函数内部可懒计算（可选）。

**组内色偏离群降权**（`resolve_duplicates` 里）：连拍几秒内相机自动白平衡几乎不变，
所以同一相似组里多数帧的 `R/G`、`B/G`（`ImageRecord.color_ratio`，cli 分析阶段按全图
通道均值算）应该很接近；明显偏离组内中位数的那张通常是白平衡失误。判定规则：

- 组内可比较成员 < 3 张、或缺 `color_ratio` 时**不判断**（没有多数参照）；
- `dev = max(|R/G − 中位数|, |B/G − 中位数|)`，`dev > 0.12` 才扣分；
- 扣分 `= min(6.0, (dev − 0.12) × 12.0)`，只影响择优排序，不改变各自分数；
- 整组都偏色（同一光源）时中位数也偏，不会误伤。

为什么不在单张图上判色偏：单张图分不清「白平衡错」和「场景本来就暖」（日落、
蓝调、钨丝灯室内）。只有组内有多数参照时才可靠。实测连拍 10 张（1 张偏暖
×1.25/−28% B、3 张完美副本、其余各 1 种劣化）：改之前偏色那张综合分 70.01 胜出，
改之后扣 6 分、完美那张 67.91 胜出。

### 4) `report.py`（worker B）

```python
def write_csv(records: list[ImageRecord], path: str) -> None
    # 列（15 列，UTF-8 带 BOM，Excel 双击不乱码）：
    # rank,verdict,grade,final_score,tech_score,aesthetic_score,content_score,semantic_score,
    #    width,height,pixels,fmt,rel,duplicate_of,reasons
    # fmt 用 scoring.format_key：JPG / PNG / CR3（独立 RAW）/ JPG+CR3（RAW 配对）
def write_json(records, path: str) -> None
    # {"generated_at","count","summary","records":[...]}；records 里含 pixels / fmt / raw_path
    # summary 除 verdict / 等级计数外还有 formats（格式分布，如 {"JPG": 12, "JPG+CR3": 3}）
def write_html(records, path: str, title: str = "自动挑图报告", thumb_dir: str | None = None,
               thumb_side: int = 360) -> None
    # 生成单文件 HTML（缩略图写成 base64 内嵌 data URI，保证离线/单文件可看），
    # 包含：顶部统计卡片（总数/选中/重复/淘汰/耗时）、等级分布、格式分布、
    # 按 final_score 降序的缩略图墙、每张图的分数明细与格式标签、verdict 色标、click 放大。
    # 只对 verdict in ('selected','candidate') 的图生成缩略图；其余显示占位符，控制体积。
def print_summary(records: list[ImageRecord], out_dir: str) -> None
    # 控制台摘要：总数、选中数、重复数、淘汰数、各等级数量、格式分布、输出路径
```

### 5) `ai.py`（worker C）

```python
def analyze_records(records: list[ImageRecord], cfg: Config,
                    progress=None) -> None:
    """对 records 做 AI 打分，结果写入 record.ai（dict，字段见下）。
       不可用/关闭时：全部 record.ai = None（不报错）。
       progress(done, total) 可选回调。"""

def provider_available(cfg: Config) -> str | None:
    """返回当前可用的 provider 名，如 'openai'/'gemini'/'ollama'/'mock'；没有则 None。"""

def build_provider(cfg: Config) -> "AiProvider | None"
```

AI 结果字段（写进 `record.ai` dict）：
```
ok: bool
content_score: 0-100 | None     # 画面内容质量：主体清楚、无严重遮挡/水印
semantic_score: 0-100 | None    # 与 cfg.desc 的匹配度（没给 desc 时 None）
has_person, person_count, watermark, scene, tags, reason, error, provider
```
Provider 实现（全部用 `urllib.request`，超时/重试 2 次/失败软降级）：
- `openai`：`{base}/chat/completions`，`model` 默认 `gpt-4o-mini`，消息含 `image_url: data:image/jpeg;base64,...`；要求模型返回严格 JSON。
- `gemini`：`https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`，默认 `gemini-2.0-flash`，`inlineData` 传图。
- `ollama`：`http://127.0.0.1:11434/api/chat`，默认 `qwen2.5vl:7b`/`llava`。
- `mock`：**不联网**，按文件名 hash 生成稳定伪结果（供测试）；`cfg.ai_provider=='mock'` 时启用。
- `auto`：按顺序探测：环境变量 OPENAI_API_KEY → GEMINI_API_KEY → ollama 端口 → mock(若显式) → 都没有返回 None。
- 每张图独立请求（并发用 `ThreadPoolExecutor(cfg.ai_concurrency)`），失败重试，仍失败 `ok=False, error=...`。
- 提示词要求模型输出 `{"content_score":0-100,"semantic_score":0-100,"has_person":bool,"person_count":int,"watermark":bool,"scene":"...","tags":["..."],"reason":"..."}`。解析容错（markdown fence / 前后噪声）。

### 6) Lead 负责（不要动）

`models.py`, `config.py`, `util.py`, `scan.py`, `cache.py`, `scoring.py`, `cli.py`, `__main__.py`, `__init__.py`,
`tests/fixtures.py`, `tests/run_tests.py`, `pick.bat`, `README.md`, `docs/CONTRACT.md`

#### scoring.py 的选片三档（2026-11 补）

```python
def auto_cutoff(scores: list[float], min_gap: float = 5.0, min_sample: int = 4) -> float | None:
    """降序分数找最大间隔；间隔 >= min_gap 时返回断崖上方那张的分数（可当门槛），
    否则 None（分数连续，不该切）。样本 < min_sample 直接 None。"""

def apply_selection(records, cfg) -> None:
    """门槛取最高者：
       - auto_threshold 且 keep_pct<=0：final_score >= auto_cutoff(...)；
       - enforce_min_score：final_score >= cfg.min_score；
       - keep_pct>0：排名 <= ceil(参与排名张数 * keep_pct/100)（与 cfg.top 取更严）；
       其余 rejected 并写原因（区分「低于自动门槛」「低于门槛」「超出 top」「超出前 N%」）。"""
```

实测（各 10 张合成图）：全是好片的一组最大间隔 2.7 分 → 不切全选；好坏混杂间隔 14.0 → 选 9；塌陷组 10.9 → 选 8。

## 四、测试要求

- 测试框架**不使用 pytest**：`tests/run_tests.py` 自动发现 `tests/test_*.py` 里的 `test_*` 函数并执行。
- 每个 worker 必须为自己的模块提供 `tests/test_<module>.py`，全部用合成图（`tests/fixtures.py`，Lead 提供），不依赖用户磁盘上的真实图片。
- 运行方式：
  ```
  cd autopick
  /c/Users/life2/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe tests/run_tests.py
  ```
- 必须覆盖的关键断言：
  - `test_quality.py`：清晰棋盘图 `sharpness` 明显高于高斯模糊图（差 >20）；纯白图 `exposure` 明显低于正常曝光图；深色图 `exposure` 低；`tech_score` 在 0-100。
  - `test_aesthetic.py`：主体偏离中心的图 `composition` 低于主体在三分点的图；纯灰图 `saliency` 低；`aesthetic_score` 在 0-100。
  - `test_dedupe.py`：原图+轻微噪点图汉明距离 <= 阈值且被分到同一组；两张不同图分不同组；`resolve_duplicates` 只留 1 张 selected；组 id 正确。
  - `test_report.py`：CSV 行数正确且能按 utf-8 读回；HTML 含 `<html>`、图片 data URI、分数文本。
  - `test_ai.py`：mock provider 结果字段齐全、`ok=True`、分数在 0-100；`provider_available` 对 `ai_provider='off'` 返回 None；坏 JSON 响应解析不崩。

## 五、分工与写入作用域（严禁越界）

| 成员 | 可写文件 |
|---|---|
| worker A | `autopick/quality.py`, `autopick/aesthetic.py`, `tests/test_quality.py`, `tests/test_aesthetic.py` |
| worker B | `autopick/dedupe.py`, `autopick/report.py`, `tests/test_dedupe.py`, `tests/test_report.py` |
| worker C | `autopick/ai.py`, `tests/test_ai.py` |
| Lead | `models.py`, `config.py`, `util.py`, `scan.py`, `cache.py`, `scoring.py`, `cli.py`, `__main__.py`, `__init__.py`, `tests/fixtures.py`, `tests/run_tests.py`, `pick.bat`, `README.md`, `docs/CONTRACT.md` |

## 六、Python 环境

```bash
PY=/c/Users/life2/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe
cd /c/Users/life2/Documents/deepseek-harness/default-workspace/autopick
"$PY" -m autopick --help
"$PY" tests/run_tests.py
```
