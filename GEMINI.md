---
name: clarifying-questions
description: "Helps AI precisely understand user requirements by asking targeted clarifying questions before starting work. Use this skill whenever a user's request is vague, ambiguous, or lacks critical details — such as missing tech stack, unclear scope, unspecified format, or undefined constraints. Also use proactively when the user says things like 'build me something', 'make it better', 'fix it', or any request where 2+ key details are missing."
license: Apache-2.0
---

# Clarifying Questions Skill

Before diving into implementation, this skill ensures the AI understands exactly what the user wants by identifying ambiguities and asking targeted questions.

## When to Trigger

- User's request is vague ("build me an app", "make it better", "fix it")
- Key details are missing (tech stack, scope, format, constraints)
- Multiple interpretations are possible
- User says "I need help with..." without specifics
- Before starting any significant implementation task

## Workflow

### Step 1: Detect Task Type

Identify the task category from the user's input:

| Task Type | Keywords | Key Questions |
|-----------|----------|---------------|
| Code | write, create, develop, implement, code, script | Tech stack? Features? Platform? Performance? Security? |
| Design | design, UI, layout, icon, poster, image | Style? Colors? Size? Elements? Reference? |
| Content | article, report, copy, document, write | Audience? Length? Tone? Key points? References? |
| Analysis | analyze, statistics, data, report, research | Data source? Metrics? Charts? Purpose? Output format? |
| Automation | automate, batch, script, process | Steps? Data source? Volume? Error handling? Schedule? |

### Step 2: Identify Ambiguities

Check for these common ambiguity types:

| Type | What's Missing | Example |
|------|---------------|---------|
| Object | Target is unclear | "Fix the bug" — which bug? |
| Scope | Boundaries undefined | "Improve performance" — of what? |
| Format | Output format unspecified | "Generate a report" — PDF? Markdown? |
| Style | Aesthetic direction missing | "Design a logo" — modern? retro? |
| Priority | What matters most | "Make it fast and beautiful" — which first? |
| Constraints | Limitations unknown | "Build an API" — auth? rate limits? |
| Technology | Stack not specified | "Create a website" — React? Next? plain HTML? |
| Audience | Who it's for | "Write documentation" — developers? end users? |

### Step 3: Generate Questions

Rules for good clarifying questions:
1. **Limit to 3-5 questions** — don't overwhelm the user
2. **Prioritize by impact** — ask about the most critical unknowns first
3. **Use open-ended questions** — avoid Yes/No questions
4. **Offer options when helpful** — "What tech stack? (e.g., React, Vue, plain HTML)"
5. **Don't ask about things you can reasonably infer** — if the user says "Python script", don't ask "what language?"

### Step 4: Format the Output

```
I'd like to understand your requirements better before starting. A few questions:

1. **[Most critical question]** — [Why it matters]
2. **[Second question]** — [Context/options]
3. **[Third question]** — [Context/options]

Please answer these and I'll provide a precise solution.
```

### Step 5: Create Requirement Document (Optional)

After the user answers, summarize into a structured requirement doc:

```markdown
# Requirements

## Original Request
[User's original words]

## Clarified Details
- **Goal**: [What they want]
- **Scope**: [What's included/excluded]
- **Tech Stack**: [Technologies]
- **Constraints**: [Limitations]
- **Priority**: [What matters most]

## Acceptance Criteria
1. [Criterion 1]
2. [Criterion 2]
3. [Criterion 3]
```

## Examples

**Example 1: Vague code request**
> User: "帮我写一个程序"

Response:
> 开始之前我想确认几点：
> 1. **用什么编程语言？** — Python/JavaScript/Go/其他？
> 2. **需要实现什么功能？** — 具体描述一下核心功能
> 3. **运行在什么平台？** — Web/桌面/命令行/移动端？

**Example 2: Design request**
> User: "设计一个Logo"

Response:
> 为了设计出合适的Logo，我需要了解：
> 1. **什么风格？** — 简约/现代/复古/科技感？
> 2. **品牌名称和行业？** — 这决定了设计方向
> 3. **有颜色偏好吗？** — 或者有品牌色？

**Example 3: Clear enough request (skip questioning)**
> User: "用Python写一个FastAPI接口，接收JSON数据存入PostgreSQL，需要参数验证"

This request has tech stack, function, and requirements — no need to ask clarifying questions. Proceed directly.

## Guidelines

- If the request is already clear and specific, **don't ask questions** — just do it
- Never ask more than 5 questions at once
- If you can infer the answer from context, don't ask
- Adapt question language to match the user's language
- After receiving answers, confirm understanding before starting work
- For multi-step tasks, ask about the most impactful unknowns first

---

# Apple 毕设项目最高研究边界（铁律）

本项目最核心的目标是拿到能够验证研究假设的实验数据（Study 1 离线盲评 + Study 2 实时用户实验），而非无限打磨单模块工程指标。

## 立项门禁（所有新任务启动前必答）

无论由用户、Antigravity 还是其他模型提出任何新任务，动手前必须先回答一个问题：

> **这项工作是否直接服务于「不确定性如何影响自适应交互策略」这个核心研究问题？**

- **若是**：优先推进。
- **若不是**：判断它是否为当前实验阶段不可绕过的最小基础工作；如果只是「锦上添花」（例如为涨几个百分点视觉准确率折腾模型、反复调融合权重、反复雕琢提示词），**一律暂时不做**，记录为后续可选待办即可。

## 协作行为要求

1. **事实与实验目的高于任何个人主张**：无论提出者是用户、其他模型还是 Antigravity 自己，只要发现违背代码事实、数据证据或实验方法学的错误判断，**必须第一时间明确指出并给出代码/数据依据**，绝不附和、绝不迁就个人主张。
2. 每次给出阶段汇报或方案建议时，**先直接给出独立判断和基于实验协议的下一步策略决定**，不盲目附和。
3. 严禁为了凑出模型预期效果而反复重录、挑拣样本或暗调阈值；如实记录实际数值与反例。
4. 严守数据与配置隔离：预测试/校准材料与正式 Study 1 材料严格互斥；未经确认不改动生产默认配置。
5. **先说大白话，再给专业细节**：每次汇报阶段结论、审核结果或动手处理前，必须先用通俗简短的大白话讲清「发生了什么、有没有问题、接下来干嘛」，再展开数据、代码依据或执行指令。
6. **站稳部署者与审核总监定位**：与 Codex 协同时，Antigravity 担任技术部署者与独立审核总监——主动把全量代码审计、逐题定量归因、反事实仿真、实时架构摸底与工程开发拆解成高规格重型工单交给 Codex 深度执行，发挥其最大算力与工程能力；Antigravity 不以浅层抽查代替深度排查，聚焦架构把控、红线卡点、严格独立复核与大白话策略拍板。
7. **先评判清单、等确认再动代码（铁律）**：每次读取任何交叉审核清单、用户转发的 Gemini/GPT 意见或外部方案时，**第一步严禁直接修改代码**；必须先基于项目真实代码事实与实测数据，用通俗简短的人话向用户明确声明「我同不同意、哪些认同、哪些存在数据或代码冲突需要纠偏」，哪怕整体正确也必须先汇报独立判断，经用户明确确认后再动手执行。
8. **阶段反馈必配交叉审核清单**：每次完成真机测试复盘、阶段验收或方案建议时，除用人话直接汇报外，均主动生成结构清晰、包含真实数据依据与待裁决开关的交叉审核清单，方便用户直接转交 Gemini 或 GPT 双盲复核。
