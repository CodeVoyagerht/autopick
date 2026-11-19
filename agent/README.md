# autopick 的 Agent + Skill 形态

autopick 有两副面孔：

| 面孔 | 是什么 | 装在哪 | 什么时候生效 |
|---|---|---|---|
| **Skill** | 一份操作手册，告诉任何带 `skill` 工具的 agent「怎么用 autopick 挑图」 | `C:\Users\life2\.dsh\skills\autopick\SKILL.md` | DSH 扫描技能目录，新会话就能看到 |
| **Agent preset** | 一个叫「挑图师」的预设：标准能力面 + 挑图专用的 persona 与铁律 | `C:\Users\life2\.dsh\profiles\desktop\agent-presets\autopick\`（`preset.yml` + `agent.cordis.yml`），并在 profile 的 `cordis.patch.yml` 里用一个 `- insert:` 块注册 `autopick-preset` | 重启 DSH 后，新建会话的预设选择器里出现「挑图师」 |

这个目录里的文件是**源**，上面两处是**安装位**。改完要复制过去，两边保持一致（以安装位为准）。

## 它管什么

- 源目录只读，写入只落在源目录同级的 `<目录名>_pick\`，分三档：`--dry-run`（不建目录、不写报告，缓存走 `%TEMP%`）→ `--no-copy`（默认姿势，写报告 + 缩略图，不复制图片）→ 去掉 `--no-copy` 才复制精选图。
- 用户明确说「把选中的拷出来」才复制到 `<源目录>_pick\selected\`。
- 不删除、不移动、不改名原图；`--copy-mode move` 除非用户明确同意否则不用。
- 交付必须带数字（扫到/选中/重复/坏图/各等级张数/第一名分数）。

域知识（参数表、评分细节、工作流、常见坑）全在 `SKILL.md` 里，按需加载；persona 只写身份和铁律。这样 persona 常驻上下文不会太贵。

## 怎么改

1. 改 `SKILL.md`：直接改安装位 `C:\Users\life2\.dsh\skills\autopick\SKILL.md`，新会话生效（skill 目录是动态扫描的）。
2. 改 persona / 能力面：改 `preset/agent.cordis.yml`，复制到安装位，**重启 DSH** 生效。
3. 改名字/描述：`preset/preset.yml` 的 `name` / `description`（同时改 `cordis.patch.yml` 里 `autopick-preset` 行的 `name`/`description`，两处要一致）。

## 怎么回滚

1. 删掉 `C:\Users\life2\.dsh\profiles\desktop\cordis.patch.yml` 里的这个 `- insert:` 块：

   ```yaml
   - insert:
       - id: autopick-preset
         name: '@deepseek-ai/dsh-agent-preset'
         config:
           id: autopick
           name: 挑图师
           description: ...
           plugins:
             - id: autopick-composition
               name: 'cordis:include'
               config:
                 path: ./agent-presets/autopick/agent.cordis.yml
   ```

2. 删掉 `C:\Users\life2\.dsh\profiles\desktop\agent-presets\autopick\` 目录。
3. `C:\Users\life2\.dsh\skills\autopick\` 可以留着，skill 和 preset 互不依赖。

⚠️ 顶层写 `- id: autopick-preset` **不会生效**：loader 里顶层 `- id:` 是「覆盖已存在的行」，新条目必须放进 `- insert:` 块（`mcp-clawchat` 也是这么写的）。上一版就栽在这里，重启后 loader 里查不到。

改 patch 之前的备份：`C:\Users\life2\.dsh\profiles\desktop\cordis.patch.yml.bak-20261115-autopick`。

⚠️ 这个 profile 的 `cordis.patch.yml` 有个前例：UI 设置改动会整体序列化写回，把非 UI 的行抹掉（文件里 63-65 行有注释记录了 2026-11-15 15:14/15:19 被抹掉后手动恢复的经过）。所以改完这个文件后，别同时在 GUI 里改设置；如果发现 `autopick-preset` 行消失了，从备份或本目录重建。

## 已验证 / 未验证

已验证：

- 两份 YAML 都能被 DSH 自带的 `yaml` 库完整解析；`agent.cordis.yml` 解析出 19 个条目、3 个 group（planning / compaction / delegation）。
- 25 个 `@deepseek-ai/*` 插件包在运行时全部能 resolve，没有拼错或缺失。
- 结构和生效中的 `agint-preset` 逐行一致（persona / agent-instructions / shell / fs / skills / plan / compaction / delegation / 交互 交付）。
- skill 已出现在技能 catalog 里（`autopick`）。
- **preset 已进 live loader**：重启后 `cordis_inspect_query(Config.listConfigs, name=@deepseek-ai/dsh-agent-preset)` 返回 6 条，含 `include:autopick-preset`（status: schema）。
- **技能被一个独立 agent 照着跑通过**（2026-11-19）：用 8 张 PIL 合成图（不是真实照片）走完工作流 A，源图 SHA256/LastWriteTime 前后逐一相同、报告生成、数字自洽；同时抓出 9 个文档问题，已修（dry-run 缓存改走 `%TEMP%`、工作流 A/B/C 全部改成 PowerShell 写法、等级统计口径、thumbs 只含选中图、`--no-copy` 打印「未复制」、PowerShell `2>&1` 的 ErrorRecord 坑、测试用完整 python 路径）。
- **第二轮独立代码审计**（2026-11-19，只读审查 + 合成数据复现）报了 14 项，已修 13 项并补测试：大 JPEG 的 width/height/pixels 记错（draft 降采样后再取尺寸，5000×5000 被记成 1250×1250）、`--include` 实际是替换而非文档写的「额外包含」、缓存指纹漏掉 `dhash_size`、`cache.prune` 会清掉共享输出目录里其他源的缓存、配置零校验（`jobs:"many"` 扫完才崩）、`--weights` 非法/全零静默退回算术平均、`--thumb-side 0/-5` 静默忽略、`--jobs/--ai-max` 负数无提示、重复跑旧 `selected\`/`thumbs\` 残留、单张复制失败中断整批、`--copy-mode link` 是硬链接却未警告、JSON 缺 `pixels`、重复图卡片把序号当排名。第 14 项（测试同步）已并进 `tests/test_scan.py`。全量 93/93 通过；网页版重启后用 3000×2000 合成图验证尺寸记录正确。

未验证：

- 在 GUI 里新建会话选「挑图师」、跑一次真实会话——需要你手动点一次。如果选择器里没有「挑图师」，说明 patch 没生效，按上面「怎么回滚」+ 检查 `cordis.patch.yml` 现场。
