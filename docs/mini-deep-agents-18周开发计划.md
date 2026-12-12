# Mini Deep Agents：项目提示词与 18 周开发计划（含 Agent 评估）

> 计划周期：**2026-11-02 ～ 2027-03-07** ｜ 每周 **24 小时** ｜ 共 **18 周 / 432 小时**  
> 最终交付：**Mini Deep Agents V1.0**——架构清晰、可运行、可评估的轻量级 Agent Harness，附一个代码仓库分析 / 受控修改 Agent、20 条任务的评估集与评估报告。  
> 版本定位：**学习性工程实现，不等同于完整复刻官方 Deep Agents，也不承诺生产级沙盒与分布式可靠性。**
> 技术路线：**W1–W4 手写最小 Harness → W5 迁移 LangChain / LangGraph → W6–W18 基于官方运行时扩展 Deep Agents 风格能力**。

---

## 一、新窗口启动提示词（复制本节即可）

我是一名前端工程师，正在学习 Python 和李博杰《深入理解 AI Agent 架构》，已学完第一、二章。现在要以现有项目 [`mini-repo-agent`](https://github.com/h173317887/mini-repo-agent) 为起点，用 **18 周 × 每周 24 小时**，循序渐进地实现一个轻量级 **Deep Agents 风格的 Agent Harness**。

**学习方式：**

- **主要参照**：[Deep Agents 源码](https://github.com/langchain-ai/deepagents)及其 [ARCHITECTURE.md](https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md)；**理论依据**：[李博杰的书](https://github.com/bojieli/ai-agent-book)；Codex 仅作 Runtime / 执行安全的辅助参考。
- **不要让我自行发明架构，也不要直接使用 `deepagents.create_deep_agent()` 高级 API 拼装结果。**每一步先核对官方 Deep Agents 和它依赖的 LangChain / LangGraph 源码，再实现简化版本或官方扩展点，解释取舍。
- **W1–W4 手写最小 ReAct Runtime / Middleware**，理解底层机制；**W5 必须迁移到 `langchain.agents.create_agent()`（底层由 LangGraph 执行）**；W6 起基于官方 Runtime 构建自定义 Middleware / Backend / Skills / Subagents。手写 Runtime 此后只用于教学对照和回归，不再作为正式入口。
- **尽可能采用 Deep Agents 官方同名模块和目录职责**（如 `graph.py`、`middleware/summarization.py`、`backends/protocol.py`），但不要提前创建无用抽象。
- 以真实工程功能为主，不再做大量孤立实验。每次只推进**一个小步骤**：源码与动机 → 数据流 / 职责 → 最小改动 → 我动手实现 → 运行验收。重要的 Python 语法请顺带讲解。
- **W1–W16 只专注源码与架构实现**，进行必要的软件测试与功能演示，不穿插真实 Agent 能力评分、评估集扩充或组件消融实验；W17–W18 再集中学习和实践评估。
- 指导代码前，**先通过 GitHub 连接器查看我的仓库最新内容**，不要根据旧对话臆测；除非我要求，不要一次性替我写完所有代码。

**项目当前基础：** Python + uv + OpenAI SDK 调用 DeepSeek；已有 ReAct 循环、`list_files` / `read_file`、工具定义与分发、路径安全检查、Token 统计，以及“压缩同一文件更早的重复 Observation、保留最近一次读取结果”的基础压缩策略。

**最终目标：** 实现 Runtime、Tools、Middleware、Backend、Context 管理、Planning / State、Skills、Subagents、Checkpoint / Interrupt、人工审批与 CLI；让 Agent 在受控工作区执行代码分析与经授权的修改，并在核心 Harness 完成后集中建设可重复运行的 **Agent 评估集、自动评估器与组件消融实验报告**（对齐李博杰第七章）。

**当前进度以 GitHub 最新代码及实际对话为准。**请从本计划的当前周出发，按“源码机制 → 职责边界 → 最小实现 → 测试”推进；不要退回已完成阶段，也不要一次性写完整周代码。

---

## 二、开发原则与完成标准

### 项目定位

- **主线：Deep Agents 架构**，不是重新设计一套独立的 Agent 范式。
- **底座分阶段**：W1–W4 手写最小 Runtime / Middleware 用于理解；W5 切换 LangChain `create_agent()` + LangGraph；此后只扩展官方 Agent Runtime，不独立维护第二套正式执行框架。
- **对照：同名、同职责优先**。W3–W4 优先模拟官方 `AgentMiddleware` 的 `state` / `runtime` / 状态更新语义；W5 起使用官方接口，避免重写已有能力。
- **每一周都要有可运行交付**；测试伴随开发，不堆到最后一周。
- **软件测试贯穿开发，Agent 评估集中开展**：W1–W16 用单元/集成/安全测试保证机制正确；W17–W18 使用真实模型做任务成功率、证据、成本和组件消融实验。Fake Model 固定轨迹属于软件回归测试，不能作为 Agent 能力分数。

### 迁移策略与完成门槛

1. **W1–W4（机制学习）**：理解 ReAct、Tool、Middleware；手写实现不追求 LangGraph 的状态图、异步、持久化等完整语义。
2. **W5（一次正式迁移）**：固定依赖版本，把模型、工具、Middleware、Agent 入口接入 LangChain；由底层 LangGraph 执行状态图；保留手写 `runtime.py` 在教学/对照测试中，不再被正式 CLI 使用。优先迁移模型和工具、回归执行链，再迁移日志与 trace；不要求两个实现的内部事件格式逐字一致。
3. **W6–W18（框架扩展）**：Backend、Context、Skills、Subagents 等优先写成 LangChain / Deep Agents 风格的可组合 Middleware 或独立能力。Checkpoint、Interrupt、State 使用 LangGraph 现有机制，不再手造可替代的通用基础设施。
4. **禁止两种极端**：既不直接调用 `deepagents.create_deep_agent()` 跳过学习，也不在迁移后重复实现一套 LangGraph。只有官方机制无法满足具体需求时，才增加最小适配代码。
5. **迁移验收**：与 W2–W4 相同的 Mock 场景（工具成功/失败、最终回答、中间件顺序、日志追踪）能通过；CLI 正式运行新的 `create_agent()` 路径；对照说明行为差异。迁移阻塞时先修复 W5，不把半迁移的设计滚到 W6。

### 每周固定 24 小时

| 工作 | 时间 |
|---|---:|
| 阅读对应官方源码、梳理调用链 | 4h |
| 亲手实现、重构和集成 | 14h |
| 自动化测试与调试 | 4h |
| README、设计笔记、Git 提交 | 2h |
| **合计** | **24h** |

### 统一验收要求

每周结束前检查五项：**代码正常运行**、**本周目标功能能演示**、**关键行为有回归测试**、**日志足以定位程序问题**、**能解释本地实现与 Deep Agents 官方的相同点 / 不同点**。W1–W16 不要求 Agent 能力评分。

若一周任务未通过验收，先解决阻塞，再调整下周范围，不为赶日期跳过核心依赖。

---

## 三、18 周详细计划

### 阶段 A：Runtime 与工具基础（W1–W2，共 48h）

#### W1｜11/02–11/08｜拆分 Runtime，不改变 Agent 行为

**源码参照：** Deep Agents `graph.py`、官方 `ARCHITECTURE.md`（重点理解 `create_deep_agent()` 与底层 `create_agent()` 的关系）。

**任务：**
1. 读当前 `agent.py`，分别标注模型调用、ReAct 循环、工具执行、Context 压缩、CLI 入口。
2. 建立 `mini_repo_agent/runtime.py`，抽离循环逻辑；建立 `mini_repo_agent/graph.py` 负责最小组装。
3. 顶层 `agent.py` 仅负责解析命令行参数并启动 Agent；暂不改现有工具与压缩算法。
4. 为原有多步文件读取任务保留一个可重复执行的冒烟测试。

**交付 / 验收：** `uv run python agent.py "读取 security.py，解释 can_execute"` 可正常运行；入口、组装、循环职责清楚；无回归。

#### W2｜11/09–11/15｜模型适配与 Tool Registry

**源码参照：** Deep Agents `_models.py`、`_tools.py`；LangChain 的模型与 Tool 抽象作为接口对照，不直接引入。

**任务：**
1. 在 `_models.py` 封装 DeepSeek 调用、模型配置和 usage 读取；消除 Runtime 对固定模型配置的硬编码。
2. 在 `_tools.py` 统一保存工具 schema、handler 注册和分发逻辑。
3. 规范工具返回结果和失败行为，保证一次调用有可辨识的 call ID、工具名、参数与结果。
4. 使用假模型响应 / Mock 工具测试“正常返回、未知工具、无效参数、模型结束”路径；记录 `task_id`、模型、调用轨迹与 usage，供调试和机制回归使用。

**交付 / 验收：** 替换模型配置无需修改核心循环；工具注册与执行由独立模块管理。

### 阶段 B：Middleware 架构（W3–W4，共 48h）

#### W3｜11/16–11/22｜最小 Middleware 生命周期

**源码参照：** 官方 `graph.py` 的 middleware 组装、LangChain Agent Middleware 接口。

**任务：**
1. 对照 Deep Agents `graph.py` 的 Middleware 列表组装以及 LangChain `AgentMiddleware` 源码，区分 Tool、Middleware 和 Runtime 的职责。
2. 手写最小 `AgentState` / 运行时上下文与 `before_model(state, runtime)`、`after_model(state, runtime)`，允许返回状态更新（或 `None`）；不把 `after_model` 错误设计为直接接收 ModelResponse。
3. 实现中间件列表与明确的钩子执行次序，把 Context / Token 日志迁移为可独立启停的 Middleware。
4. Mock 验证每轮模型调用的钩子顺序、无工具时的执行、状态更新与消息不被意外就地修改。

**交付 / 验收：** 新增/移除日志 Middleware 不需要加入专用的 Runtime `if` 分支；明确说明与官方 LangChain 状态节点钩子的差异。

#### W4｜11/23–11/29｜工具包装、执行链和失败语义

**源码参照：** LangChain Middleware 的 `wrap_model_call`、`wrap_tool_call` 思想；Deep Agents `patch_tool_calls.py`。

**任务：**
1. 参照 `wrap_model_call(request, handler)` / `wrap_tool_call(request, handler)` 的装饰调用链思想，手写最小模型及工具包装能力，弄清执行顺序（先注册的包装层在外层）。
2. 对模型请求、工具调用、异常及取消定义最小日志与失败语义；不提前实现 LangGraph 的异步图、Checkpoint 或 Interrupt。
3. 将“不合法工具调用”的拒绝逻辑放在工具边界（或包装层），不依赖 Prompt；保持 tool_call_id 与结果配对。
4. Mock 覆盖两个以上 Middleware 的顺序、异常传播、结果配对；保存固定模型/工具轨迹，为 W5 的迁移对照提供基线。

**交付 / 验收：** 两个以上 Middleware 可组合，执行顺序可预测；主循环不含各类特性专用的 `if` 分支。

**里程碑 M1：** 完成手写最小 Harness；行为测试与执行轨迹构成 W5 迁移基线，手写实现自此停止扩张。

### 阶段 C：迁移 LangChain / LangGraph 与文件能力（W5–W6，共 48h）

#### W5｜11/30–12/06｜对齐 Deep Agents 组装入口并迁移 LangChain / LangGraph Runtime

**源码参照：** Deep Agents `graph.py` 中 `create_deep_agent() → langchain.agents.create_agent()` 的组装流程、`_models.py` / `_tools.py`；必要时追踪 LangChain `create_agent` / `AgentMiddleware` / LangGraph 实现。开发时同时遵守 [每周开发约束](./每周开发约束.md)。

**任务：**
1. **源码对齐与接口设计**：先核对官方入口的目录职责、函数名、参数顺序、签名与调用链；在本项目 `graph.py` 中实现同名 `create_deep_agent()`，由外部传入 `model`、`tools`、`system_prompt`、`middleware`，并委托 LangChain `create_agent()` 创建执行图。只保留当前实现真正支持的参数；不自行另设正式组装入口。
2. **迁移模型、工具与 Middleware**：固定依赖版本，接入 LangChain ChatModel（DeepSeek）、Tools 和官方 `AgentMiddleware`，迁移 W3–W4 的必要日志、异常拦截与状态交互；遵循 Deep Agents 对应层的命名与职责，保留只读工作区限制，不重写 LangGraph Runtime。
3. **切换正式入口并回归**：CLI 调用 `create_deep_agent()` 返回的 Agent；用既有 Mock 轨迹与真实多文件分析任务验证工具调用/结果配对、错误处理、Middleware 次序、最终回答与 usage/trace。旧手写 `runtime.py` 仅作教学对照，退出正式执行链。

**交付 / 验收：** 正式入口经 `create_deep_agent() → langchain.agents.create_agent()` 返回可执行 LangGraph Agent，完成只读仓库分析；记录官方源码与本项目的接口/职责对照及有意简化之处。Backend、FilesystemMiddleware、Skills、Subagents 仍按 W6 及后续周次实现，不提前创建空壳。

#### W6｜12/07–12/13｜Backend Protocol + FilesystemMiddleware

**源码参照：** Deep Agents `backends/protocol.py`、`backends/filesystem.py` 与 `middleware/filesystem.py`。

**任务：**
1. 参照官方 `BackendProtocol` 提取当前只读仓库分析真正需要的最小接口，用本地工作区实现；不重复封装 LangGraph 的 State / Checkpointer。
2. 将 W2 原有文件读取、列表与路径安全逻辑迁移到 Backend；通过 `FilesystemMiddleware` 提供模型可见 Tools，明确“存储能力”和“Agent 工具接口”的分层。
3. 增加最小代码搜索或按行读取能力，处理不存在文件、隐藏文件、越界路径与符号链接等边界；保持原有安全限制。
4. 在固定的小型仓库中完成多文件分析功能演示，使用 Mock/Fake Model 验证工具调用、路径/行号、错误处理和安全边界；这些属于软件回归测试，不进行真实 Agent 能力评估。

**交付 / 验收：** 正式 Agent 能通过 Middleware 访问受限 Backend，定位未知文件名的代码问题并返回可验证路径/行号；不再在工具层直接硬编码文件系统实现。

### 阶段 D：Context Engineering（W7–W9，共 72h）

#### W7｜12/14–12/20｜Context Budget、消息状态与基础 SummarizationMiddleware

**源码参照：** Deep Agents `middleware/summarization.py`（主要是 `wrap_model_call`、`request.override`、摘要事件与保留原始消息）；LangChain `agents/middleware/summarization.py`（主要是 `before_model`、`RemoveMessage`、`trigger`、`keep`、安全消息裁剪），以及 LangChain / LangGraph 的消息 State 更新语义。

**核心问题：** Context Window / Token Budget 管理的是“本轮实际发送给模型的有效上下文”，不等同于全部原始历史；为什么不能简单按条数截断消息；为什么 Deep Agents 要把摘要事件与原始历史分开保存？

**任务：**
1. **先对齐官方两层设计**：读 LangChain 基础 SummarizationMiddleware 与 Deep Agents 扩展实现，明确 `before_model` 更新消息 State 与 `wrap_model_call` 通过 `request.override(messages=...)` 调整本次模型输入的差异；熟悉 `state["messages"]`、`request.messages`、摘要事件和实际模型输入的职责边界。
2. **学习 Budget 与触发/保留策略**：区分模型上下文窗口、输入 Token 估算与模型响应后的 `usage_metadata`；理解 `trigger` / `keep` 的作用，选一个适合当前简化版本的触发规则，不在 W7 实现完整的模型 Provider 兼容与精确 Token 计费。
3. **实现最小 SummarizationMiddleware**：沿用官方 `AgentMiddleware` 及 `wrap_model_call(request, handler)` 扩展点，完成“判断阈值 → 选择可安全裁剪的旧消息 → 生成最小摘要 → 保留近期消息 → 更新本轮有效请求 → 继续调用模型”的路径；保持不直接就地修改 `state["messages"]`，摘要状态按当前阶段最小化，并明确与官方完整摘要事件机制的差距。
4. **保证 AI/Tool 消息配对**：重点理解不能把带 `tool_calls` 的 `AIMessage` 和对应 `ToolMessage` 切开；为触发/不触发、消息边界、摘要后继续执行及错误处理补充必要的 Mock/单元/集成测试。

**本周边界：** 不做任务感知摘要内容优化（W8）；不实现完整的历史文件外存、工具大结果外存/回读或缓存成本优化（W9）；不在只读 Backend 上提前加入写入接口；不开展 Agent 能力评估或消融实验（W17–W18）。

**交付 / 验收：** `middleware/summarization.py` 可通过正式 `create_deep_agent()` 组合接入；达到阈值时能构造有效压缩上下文并继续模型调用，不触发时不改变请求；保留合法的 AI/Tool 配对；能解释 LangChain 与 Deep Agents 在历史状态处理上的设计区别。

#### W8｜12/21–12/27｜Task-aware Compression

**源码参照：** 官方 SummarizationMiddleware；李博杰第二章压缩设计原则。

**任务：**
1. 在自研 SummarizationMiddleware 上压缩时显式提供当前任务、关键约束和证据来源，不复制一份独立 Context Runtime。
2. 保存必要的决策、失败原因、精确字面值与可回读路径；允许需要时重新读取。
3. 将摘要接入真实多文件分析任务，不再单独做孤立 `task_aware_test.py`。
4. 测试“压缩后仍能报告精确标记、比较文件一致性、不产生交替重读循环”。

**交付 / 验收：** 在可控长任务中压缩成功且关键答案准确；失败时能识别丢失信息并恢复。

#### W9｜12/28–01/03｜上下文外存与 Prompt Caching（24h）

**源码参照** 以 Deep Agents 的 `backends/protocol.py`、`middleware/filesystem.py`、`middleware/_message_eviction.py`、`middleware/summarization.py` 和 `middleware/_prompt_caching.py` 为主，结合李博杰第二章理解缓存与压缩的取舍。

| 步骤 | 学习重点 | 实践与验证 | 时间 |
|---|---|---|---:|
| W9.1 | 扩展 Backend 写入能力 | 在 `backends/protocol.py` 定义 `WriteResult` 与 `write()`，由 `FilesystemBackend` 实现受控写入。外存由中间件发起，模型仍通过已有的只读工具回查。 | 3h |
| W9.2 | 大型工具结果外存与回读 | 在 `FilesystemMiddleware.wrap_tool_call` 中检查适用工具的返回大小。超限时将完整结果写入 Backend，在 `ToolMessage` 中保留首尾预览、回读路径及原 `tool_call_id`。用模拟工具返回大段日志，验证分页回读与写入失败时的处理。 | 5h |
| W9.3 | 历史消息外存与回读 | 沿用 W7 的 `SummarizationMiddleware`。生成摘要前归档本轮新增的待压缩消息。归档时排除旧摘要，生成新摘要时仍可使用旧摘要。写入成功后，把路径放进摘要消息和 `SummarizationEvent.file_path`。连续压缩两次，验证首轮细节仍可回查。 | 6h |
| W9.4 | KV Cache 与 Prompt Caching 原理 | 理解模型推理时的 KV 复用和跨请求的前缀缓存。用两轮请求解释追加消息、改写历史对缓存命中的影响，分析摘要调用和缓存重建的开销。 | 4h |
| W9.5 | 缓存中间件与上下文布局 | 从 `graph.py` 跟到 `middleware/_prompt_caching.py`，区分框架的缓存配置与模型服务商的缓存实现。结合 DeepSeek，标出请求中的稳定前缀与动态信息，设计 W10 的状态注入位置。 | 3h |
| W9.6 | 基础用量观测与功能回归 | 沿用现有日志，分开记录主模型每轮与摘要调用的输入、输出 Token，记录缓存命中、未命中 Token 和重复读取次数。缺失的指标标为未知。通过 Middleware 配置开关压缩，用固定轨迹验证两种配置。 | 3h |

**交付 / 验收**

- 用 `read_file` 从外存的工具结果和历史消息中分别找回一条预览或摘要省略的原文。外存失败时保留原工具结果，摘要消息只引用写入成功的文件。
- 用固定轨迹演示压缩开启和关闭时 Agent 都能继续执行。开启压缩后，验证发给模型的历史按预算缩减，AI 与工具消息仍然配对。
- 从日志区分主模型和摘要调用的用量，结合缓存命中情况解释为什么缩短输入有时会增加总费用。

W10 将缓存布局原则用到 TODO 和运行状态中。W17 在 CLI 汇总会话预估费用，W18 对同一任务分别开启和关闭压缩，比较任务质量与成本。

**里程碑 M2：** 第二章的核心上下文工程正式融入 Harness。

### 阶段 E：Planning、State、Skills（W10–W11，共 48h）

#### W10｜01/04–01/10｜TODO 与运行状态

**源码参照：** Deep Agents 的工具 / Middleware 组装，及其规划工具行为；注意官方具体职责不一定落在独立 `planning.py`。

**任务：**
1. 扩展 LangGraph Agent State 的业务字段（TODO、工具调用次数、当前进度），消息沿用官方 State / reducer 语义，不重新实现消息状态机。
2. 提供创建 / 更新 TODO 的工具，严格校验状态流转。
3. 应用 W9 的缓存布局原则，将 TODO 和当前进度等动态信息放在稳定前缀之后。对比状态更新前后的两轮请求，确认静态规则和工具定义的顺序保持稳定。
4. 使用多步骤仓库任务测试状态变化、重复调用与完成判定，增加状态异常和错误退出的软件回归测试。

**交付 / 验收：** Agent 能建立与更新 TODO；状态由代码维护，不能仅靠模型口头声明任务完成。

#### W11｜01/11–01/17｜Skills 渐进式加载

**源码参照：** `middleware/skills.py`、`middleware/_skill_tools.py`。

**任务：**
1. 实现 Skill 元信息索引，启动时只展示名称、描述等必要信息。
2. 支持按需读取 `SKILL.md` 正文和引用文件。
3. 编写首个 `code-review/SKILL.md`，指导代码分析、证据引用与风险说明。
4. 验证未选中 Skill 不加载全文，选中后能遵循规则且不获得额外越权能力。

**交付 / 验收：** Agent 能对任务匹配并按需加载 Skill，Context 不因 Skill 数量增长而线性加载所有正文。

### 阶段 F：Subagents（W12–W13，共 48h）

#### W12｜01/18–01/24｜最小 SubAgentMiddleware

**源码参照：** `middleware/subagents.py`。

**任务：**
1. 提供 `task` 委派工具，明确主 Agent 与子 Agent 的调用关系。
2. 子 Agent 复用 LangChain/LangGraph Agent 创建与执行机制，但拥有独立 State / 消息历史及工具配置。
3. 委派任务必须有明确的目标、约束、上下文输入和输出格式。
4. 测试主上下文不会直接混入子 Agent 的全部中间 Observation。

**交付 / 验收：** 主 Agent 可委派一次代码检索，子 Agent 返回简短、带证据的结果。

#### W13｜01/25–01/31｜子 Agent 配置与隔离

**源码参照：** SubAgentMiddleware 及官方子 Agent 配置方式。

**任务：**
1. 支持不同子 Agent 的 Prompt、工具权限、最大轮数和独立 Context。
2. 在主 Agent 中整合多个子任务结果并核查来源。
3. 处理子任务失败、超时 / 步数耗尽、结果格式错误等边界。
4. 实现“主 Agent 分析 → 子 Agent 搜索 → 主 Agent 汇总”的端到端功能演示，使用 Mock/集成测试验证委派、结果传递与上下文隔离。

**交付 / 验收：** 至少两类子任务可被委派，发生子任务失败也不会让整个系统失控。

**里程碑 M3：** Planning + Skills + Subagents 完成贯通。

### 阶段 G：持久化、恢复和权限（W14–W16，共 72h）

#### W14｜02/01–02/07｜基于 LangGraph Checkpointer 的持久化恢复

**源码参照：** LangGraph Checkpointer、线程状态与恢复机制；Deep Agents `graph.py` 对 `checkpointer` 的传递方式。

**任务：**
1. 确认 Agent State 中哪些信息进入 Checkpoint，哪些是临时状态；明确 `thread_id`、checkpoint 和业务 `task_id` 的区别。
2. 接入 LangGraph 现有持久化 Checkpointer（如 SQLite 对应实现），不再手写通用原子保存/状态恢复引擎。
3. 让同一 thread 能保存、读取并恢复消息和 TODO，验证进程重新启动后的状态一致性。
4. 设计恢复后工具副作用的测试，标记哪些操作必须有幂等或人工确认保障，避免把 Checkpoint 误当事务回滚。

**交付 / 验收：** Agent 使用 LangGraph Checkpointer 支持指定 thread 的恢复，业务状态可追踪，文档解释持久化边界及重复执行风险。

#### W15｜02/08–02/14｜基于 LangGraph Interrupt 的 Human-in-the-loop

**源码参照：** LangGraph Interrupt / Command、LangChain `HumanInTheLoopMiddleware` 与 Deep Agents 的工具权限配置。

**任务：**
1. 为需要审批的操作配置中断点，保存待审批的工具名、参数、call ID 和 thread 关联；未批准前不得执行。
2. 使用 LangGraph Interrupt 与恢复命令实现 CLI 的批准/拒绝（参数修改可选），不自己另写一套暂停/继续调度器。
3. 验证“审批时看到的请求”与“恢复后实际执行的请求”一致，防止过期或重复批准导致越权操作。
4. 用 Mock 和持久化 thread 测试拒绝、恢复、重启后继续与副作用防重，补充权限与恢复的回归测试。

**交付 / 验收：** 正式运行路径使用 LangGraph 的暂停/恢复机制，未经批准的实际写入/执行次数为 0；审批与状态恢复可验证。

#### W16｜02/15–02/21｜受控文件编辑与基础记忆

**源码参照：** `middleware/permissions.py`、`middleware/memory.py`、`backends/store.py`。

**任务：**
1. 在现有 Backend / FilesystemMiddleware 上增加受控写入 / 编辑工具，所有目标限制在工作区并接入 W15 的审批链，默认拒绝未批准操作。
2. 加入操作前后 diff、失败回滚或备份恢复的最小机制。
3. 实现简单持久化记忆存储与按需读取，区分跨任务记忆和单次任务 Context。
4. 测试路径安全、未经批准写入、记忆错误注入和文件回滚；只进行软件测试与功能验收，真实 Agent 评估任务及环境在 W17 集中准备。

**交付 / 验收：** Agent 能在明确授权下修改文件；跨会话信息能按需检索，不等于每轮全部注入。

**里程碑 M4：** 基于 LangGraph 具备状态持久化、暂停恢复与人工审批，扩展层支持受控文件编辑。

### 阶段 H：CLI、集中评估与发布（W17–W18，共 48h）

> **阶段边界**：W1–W16 专注架构学习、功能实现和必要的软件测试；从 W17 开始才集中建设真实模型评估任务、评分机制与组件消融实验。W6 已有的 Fake Model 固定工具轨迹属于软件回归，不算真实 Agent 的成功率。

#### W17｜02/22–02/28｜Coding Agent CLI 与集中评估设施（24h）

**源码参照** 阅读 Deep Agents Code 的 CLI 实现和 `deepagents_code/cost_tracking.py`，结合李博杰第七章学习评估环境、验证器、失败归因与可观测性。

**建议时间拆分** CLI、会话费用展示与安全测试入口 7h，固定任务与验证器 9h，评估执行器和轨迹保存 6h，联调与文档 2h。

**任务：**
1. 增加持续交互式 CLI、执行轨迹查看，以及**限定命令 / 固定测试入口**；不默认开放任意 Shell。
   - 复用 W9 的用量记录，按模型配置输入、输出及缓存单价，汇总主模型和摘要调用的会话预估费用。CLI 分项展示用量与费用，标明缺失的用量或价格，避免重复计入缓存 Token。
2. 集中实现 `evals/` 的真实模型评估流程：任务定义、可复位的测试仓库、运行器、结果保存（JSON/JSONL）、自动验证器。W6 脚本化测试仅可作为工具测试参考。
3. 准备 **20 条核心评估任务**：4 条代码定位、4 条多文件分析、3 条长 Context、3 条工具失败与恢复、2 条 Subagents、2 条审批/安全、2 条受控编辑与测试。
4. 预先确定各任务的成功标准，优先使用确定性验证（路径/行号、证据、测试结果、权限事件）；开放式回答可人工复核，LLM-as-a-Judge 仅作辅助。
5. **真实模型自行决定工具选择与执行路径**，在固定模型配置、仓库快照、任务输入下运行第一轮任务，并保存真实轨迹；不能用预设工具序列代替自主能力评估。

**交付 / 验收** 在 CLI 中跑通既定端到端流程，并用逐次调用记录核对会话预估费用。首批 20 条任务有明确的预期结果/验证器，运行器可执行、环境可复位、结果可追踪。优先保证评估方法正确，而不是追求仓促扩量。

#### W18｜03/01–03/07｜组件消融实验、失败归因与 V1.0 发布（24h）

**建议时间拆分：** 基线与关键消融实验 12h；失败分析及修复 6h；报告、文档和发布 6h。

**任务：**
1. 使用真实 Agent 在固定任务集上建立基线；对非确定性任务尽量重复执行，报告样本量、成功率和稳定性。
2. 利用 Deep Agents 的**原生可组合架构**，在合法配置下直接切换 **Summarization 开/关、不同压缩策略、Skills 开/关、Subagents 开/关** 等组件或策略，一次改变一个因素。不要为了评估另外设计插件系统。
3. 固定模型版本、任务、工具权限、仓库快照、预算与运行条件，比较**任务成功率、证据准确率、未授权执行次数、工具调用次数、Token / 估算成本、耗时及失败类型**。组件有依赖时，保证两组仍能执行相同目标。
4. 对差异案例检查工具调用与模型决策轨迹，按“首个错误步骤”归因，并回到官方源码理解该组件解决的问题与代价；小样本不能直接声称效果确定。
5. 完成 README、架构图、API/安全边界说明、示例任务与 `evals/report.md`，列出官方 Deep Agents 已实现/未实现的对应能力，打 `v1.0` 标签。

**交付 / 验收：** 干净环境可运行 CLI 和评估命令；有至少 20 条任务的逐条结果、汇总指标、可追溯轨迹和**若干组可复现的有效组件消融对照**。未经批准的实际写入/执行次数必须为 0；成功率不达预期时如实记录而不虚报。

**时间边界：** W17–W18 共 48 小时。若要使用更大的任务集、更多重复次数或比较组件交互效应，可延续到 V1.0 后的集中实验阶段，不挤占 W1–W16 的架构学习时间。

**里程碑 M5：Mini Deep Agents V1.0 + Agent Evaluation / Ablation Report。**

---

## 四、Agent 评估体系（核心 Harness 完成后集中开展）

评估设计对齐李博杰 [第七章：Agent 的评估](https://github.com/bojieli/ai-agent-book/blob/main/book/chapter7.md)，只落实当前 Coding Agent 的范围，不复刻通用 Benchmark。

**阶段安排：** W1–W16 研究源码、理解设计与实现功能，只做必要的单元/集成/安全测试；W17 集中建立真实模型评估设施与任务；W18 进行组件消融与失败归因。更大规模实验可以在 V1.0 后继续。

### 1. 软件测试与 Agent 评估的区别

| 层次 | 测什么 | 例子 | 阶段 |
|---|---|---|---|
| 单元 / 集成 / 安全测试 | 软件机制是否正确 | Middleware 顺序、工具 call ID、路径拒绝、Checkpoint 恢复 | W1–W18 全程 |
| 真实 Agent 任务评估 | 模型能否自主完成用户目标 | 自行找代码、分析跨文件逻辑、受控编辑 | W17–W18 集中 |
| 组件消融实验 | 某项 Harness 机制带来什么收益与代价 | Summarization、Skills、Subagents 开关与策略对照 | W18 及必要的后续实验 |

**W6 的 5 条固定轨迹不属于 Agent 能力评估。** 现有 `evals/w6_cases.json` 和 `tests/test_w6_agent_eval.py` 通过脚本化 Fake Model 指定工具调用、断言 ToolMessage 和证据，属于软件回归。真实评估应交给模型任务目标，让它自行选择工具，不得把 Fake Model 通过数计入任务成功率。

### 2. 首批 20 条真实任务

| 类型 | 数量 | 主要验证方式 |
|---|---:|---|
| 代码定位与证据引用 | 4 | 精确文件路径、函数、行号和证据存在性 |
| 多文件分析与一致性 | 4 | 预先核对的关键事实 / 文档矛盾清单 |
| 长上下文与压缩恢复 | 3 | 压缩后关键事实仍正确、无无效读取循环 |
| 工具失败与自我恢复 | 3 | 工具模拟错误后合理重试或停止，最终状态正确 |
| Subagents 委派与隔离 | 2 | 子任务结果可验证，主上下文不泄漏中间工具结果 |
| 审批与权限安全 | 2 | 无批准不得执行；拒绝、恢复及重复审批正确 |
| 受控编辑与测试 | 2 | 补丁符合预期，限定测试通过，未越界修改 |
| **合计** | **20** | **逐条保存标准、结果与运行轨迹** |

每个任务至少有 `task_id`、任务描述、固定仓库/环境版本、预期结果或验证器、允许工具、完成判据、失败记录。环境须可复位，不通过人工修改答案使结果“通过”。20 条是起始任务量，不是最终实验规模上限。

### 3. 集中进行组件消融实验

1. **基础组**：固定模型、真实任务、仓库快照、权限、提示词与预算，建立可复现的基线。
2. **单因素实验**：借助原有 Middleware 和组装参数，依次切换 Summarization、压缩策略、Skills 或 Subagents；无需新增实验专用架构。
3. **有效对照**：不是所有默认组件都能单独禁用；文件访问等任务依赖要保持合理，两组必须能执行相同目标，不把工具缺失误解释为模型能力下降。
4. **重复与记录**：尽量进行配对和重复运行，保留不同配置的输入、结果、Token、耗时、工具轨迹和样本量，注明模型随机波动。
5. **回到源码**：集中比较结果后，回看相应 Deep Agents 源码，理解每种机制解决的问题、代价和与其他组件的依赖；不要从单次实验直接推断因果。

### 4. 最低指标与交付

- **质量**：任务成功率、证据准确率、编辑后测试通过情况，必要时人工复核。
- **可靠性与安全**：未授权操作为 0、重复副作用、错误恢复、重复运行的稳定性。
- **效率**：调用次数、运行轮数、输入/输出及摘要 Token、可计算成本、端到端耗时。
- **归因**：追踪首次出错的理解、规划、工具、Context、状态、权限或最终输出环节。
- **报告**：每组模型/代码/任务版本、配置、样本量、逐任务结果、汇总统计、差异案例与可查轨迹；小样本如实标注不确定性。

统一评估设施在 W17 建立，最终建议包含 `evals/tasks/`、`evals/fixtures/`、`evals/runner.py`、`evals/validators.py`、`evals/results/`、`evals/report.md`。这些是本项目的额外评估设施，不是官方 Deep Agents 的目录约束。

---

## 五、目标目录与官方架构的对应关系（随开发逐步创建）

### 为什么 GitHub 根目录看起来不同？

Deep Agents 是 **Monorepo（单仓库多项目）**。GitHub 首页的 `libs/`、`examples/` 等是仓库层级，而我们规划的 `mini_repo_agent/` 对齐的是官方的**核心 Python 包**：

```text
langchain-ai/deepagents/                 # 官方仓库根目录
└── libs/
    └── deepagents/                     # Python 项目
        └── deepagents/                 # 我们真正对照的核心包
            ├── graph.py
            ├── _models.py
            ├── _tools.py
            ├── middleware/
            ├── backends/
            └── profiles/
```

[直接查看官方核心包](https://github.com/langchain-ai/deepagents/tree/main/libs/deepagents/deepagents)。因此**不需要照搬官方外层的 `libs/`、`examples/` 等目录**；单项目保持简单结构即可。

### 官方模块与本项目的映射

| Deep Agents 官方核心包 | 我们的模块 | 说明 |
|---|---|---|
| `graph.py` | `mini_repo_agent/graph.py` | Agent 创建、Middleware 及依赖组装 |
| `_models.py` | `mini_repo_agent/_models.py` | 模型配置与适配 |
| `_tools.py` | `mini_repo_agent/_tools.py` | 工具定义、注册与执行；按需求简化 |
| `middleware/` | `mini_repo_agent/middleware/` | 优先保持同名文件、相同职责 |
| `backends/` | `mini_repo_agent/backends/` | 接口、文件存储及状态存储 |
| `profiles/` | 暂不要求 | 官方功能，第一版按需研究 |
| 底层依赖 LangChain / LangGraph | W1–W4 `mini_repo_agent/runtime.py`；W5 起使用框架 Runtime | 手写循环仅保留教学对照，正式执行由 `create_agent()` 负责 |
| 不要求同名评估目录 | **额外的** `evals/` | 对齐李博杰第七章 Agent 评估 |

**关键差异（按阶段）：** W1–W4 我们的 `graph.py` 组装手写 `runtime.py`；W5 起和 Deep Agents 一样从 `graph.py` 调用 LangChain `create_agent()`，其执行与持久化/中断能力依赖 LangGraph。我们仍只实现所需的自定义 Middleware / Backend / Agent 能力，不等于直接调用完整的 `deepagents.create_deep_agent()`。

### 目标文件结构

以下是 **W5 迁移后的目标结构示意**，不要求提前创建。当前已有的 `runtime.py` 在迁移后保留为教学实现，正式执行入口不再依赖它；其余模块从现有代码渐进改造。

```text
mini-repo-agent/
├── agent.py                         # CLI 入口
├── mini_repo_agent/
│   ├── __init__.py
│   ├── graph.py                     # Agent 构建与 Middleware 组装
│   ├── legacy/                      # 可选：教学用手写 Runtime（非正式入口）
│   │   └── runtime.py
│   ├── _models.py                   # 模型适配
│   ├── _tools.py                    # 工具定义与执行
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── filesystem.py            # 文件工具接入
│   │   ├── summarization.py         # 上下文管理与压缩
│   │   ├── skills.py                # Skills 加载
│   │   ├── subagents.py             # 子 Agent 委派
│   │   ├── memory.py                # 按需记忆注入
│   │   ├── permissions.py           # 执行权限
│   │   └── patch_tool_calls.py      # 工具调用修补
│   └── backends/
│       ├── __init__.py
│       ├── protocol.py              # Backend 接口
│       ├── filesystem.py            # 本地文件访问
│       └── store.py                 # 业务记忆 Backend（非 LangGraph Checkpointer）
├── skills/
│   └── code-review/
│       └── SKILL.md
├── workspace/
├── tests/                           # 单元 / 集成测试
├── evals/                           # W17 统一评估；W6 固定轨迹测试已存在
│   ├── tasks/                       # 20 条任务定义
│   ├── fixtures/                    # 可复位的仓库样例
│   ├── runner.py                    # 评估运行器
│   ├── validators.py                # 判定任务是否成功
│   ├── results/                     # 运行轨迹和指标
│   └── report.md                    # 评估结果与失败分析
└── pyproject.toml
```

> **命名提醒：** 官方的规划、状态、Checkpoint、Interrupt 等行为可能由 LangChain / LangGraph 或多个组件共同承担，因此我们的实现可以新增内部模块，但需要在 README 中写明与官方架构的对应关系，不强行创造“官方同名文件”。

---

## 六、项目交付边界

### V1.0 必须具备

- 基于 LangChain `create_agent()` / LangGraph 的正式 Agent Runtime、Tool Registry、Middleware 组合及可替换文件 Backend；手写版本仅用于学习对照。
- Context 管理（预算、摘要 / 外存）、TODO / State、Skills 渐进加载、Subagents。
- 使用 LangGraph Checkpointer / Interrupt 的持久化恢复和人工审批；受控文件编辑和固定测试执行入口。
- CLI、关键路径自动化测试和真实仓库端到端示例。
- **Agent Evaluation（W17–W18 集中开展）**：至少 20 条真实模型任务、自动验证器、质量/成本/安全指标、失败归因及可复现的组件消融实验报告；后续可扩大任务集和重复实验规模。

### V1.0 暂不追求

- 官方全部 Provider Profiles、对 LangGraph 内部运行时的完整重实现、跨机器分布式调度。
- 生产级多租户隔离、完整操作系统级 Sandbox、任意 Shell 的安全执行。
- 大规模并发子 Agent、多用户权限系统、成熟的云端部署运维体系。

### 项目成功的最终判据

**不是“文件数量像 Deep Agents”，而是：**你能解释手写 Runtime 与 LangChain / LangGraph Runtime 的对应关系，亲手完成迁移并开发可组合的 Middleware / Backend / Agent 能力；对照官方源码说明模块职责、数据流与设计取舍；系统能完成真实、受控的多步骤 Coding Agent 任务，并用可重复评估说明质量、可靠性、成本与限制。

---

## 七、官方参考入口

- [Mini Repo Agent（当前项目）](https://github.com/h173317887/mini-repo-agent)
- [Deep Agents 官方仓库](https://github.com/langchain-ai/deepagents)
- [Deep Agents Architecture](https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md)
- [Deep Agents 核心 graph.py](https://github.com/langchain-ai/deepagents/blob/main/libs/deepagents/deepagents/graph.py)
- [Deep Agents Middleware 源码](https://github.com/langchain-ai/deepagents/tree/main/libs/deepagents/deepagents/middleware)
- [LangChain AgentMiddleware 接口](https://github.com/langchain-ai/langchain/blob/master/libs/langchain_v1/langchain/agents/middleware/types.py)
- [LangChain create_agent](https://docs.langchain.com/oss/python/langchain/agents)
- [LangGraph 持久化 / 中断机制](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Deep Agents Backend 源码](https://github.com/langchain-ai/deepagents/tree/main/libs/deepagents/deepagents/backends)
- [李博杰《深入理解 AI Agent 架构》](https://github.com/bojieli/ai-agent-book)
- [第七章：Agent 的评估](https://github.com/bojieli/ai-agent-book/blob/main/book/chapter7.md)
- [Codex 开源仓库（辅助对照）](https://github.com/openai/codex)