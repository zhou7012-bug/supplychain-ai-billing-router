# 供应链智能计费与 AI 履约调度中台 (`supplychain-ai-billing-router`)

> **Python + Java 双栈企业级 AI 工程边界参考实现**  
> 严守 **“AI 仅输出结构化 JSON 与概率打分，计费核算与业务状态终裁留确定性引擎（Java）”** 的零幻觉架构红线，并落地 **BERT 快路 + LLM 兜底两级降本路由** 与 **XGBoost 混合调度池 MLOps 闭环**。

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#快速开始10-秒一键验证)
[![Java 17 Contract](https://img.shields.io/badge/Java%2017-Deterministic%20Billing-ED8B00?logo=openjdk&logoColor=white)](java-billing-contract/src/main/java/com/supplychain/billing/TieredBillingEngine.java)
[![FastAPI](https://img.shields.io/badge/FastAPI-AI%20Service-009688?logo=fastapi&logoColor=white)](#api-接口一览)
[![Zero Hallucination](https://img.shields.io/badge/Billing%20Hallucination-0%25-10B981)](#1-function-calling-零幻觉同源查价)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📊 核心工程与降本指标

| 评估维度 | 优化前 / 基线 | 优化后 / 落地效果 | 核心工程手段 |
| :--- | :--- | :--- | :--- |
| **LLM Token 消耗** | 全量走 LLM 分类（100%） | **压降 65%+** | 本地中文 BERT (`bert-base-chinese`) 置信度 `≥ 0.9` 拦截 65%~70% 高频常规品名（零 Token） |
| **常规分类 P95 延迟** | **2s+** | **< 100ms** | BERT 本地快路毫秒级直出，仅 `< 0.9` 长尾难例升级 LLM 深判 + Prompt 热更新 |
| **自然语言查价幻觉率** | LLM 口算易金额漂移 | **0%（100% 同源对账）** | LLM 抽参 → 主数据校验 → 回调确定性四级计费引擎；缺参主动追问绝不瞎报 |
| **调度队列可靠性** | 并发排重 / 大单阻塞 | **0 丢单 / 0 重复派单 / 无队头阻塞** | `Set` 幂等 + 异常 `SREM` 回滚 + 区域 `ZSet` 混合打分 + 95% 载重试算超容原分写回 |

---

## 📐 架构全景与核心闭环

### 1. 跨语言零幻觉边界与两级降本路由

```mermaid
flowchart LR
    U["用户/客服自然语言询价与品名归类"] --> GW["API Gateway / 业务微服务 (Java 17)"]
    GW -->|"OpenFeign / 超时隔离与降级"| PY["FastAPI 智能服务 (Python)"]

    subgraph ZeroHallucination["① Function Calling 零幻觉同源查价"]
        PY --> EXT["LLM 语义抽参 (始发/目的/重量/体积)"]
        EXT -->|"缺参"| ASK["主动追问补充 (绝不口算瞎报)"]
        EXT -->|"参数齐备"| MD["区域主数据校验"]
        MD -->|"回调确定性算价"| JAVA["四级计费引擎 (同城→省内→经济区→跨省)"]
    end

    subgraph CostRouter["② BERT + LLM 两级降本分类路由"]
        PY --> BERT["本地中文 BERT 推理快路"]
        BERT -->|"confidence >= 0.9 (65%~70%)"| FAST["毫秒级直出 (0 Token)"]
        BERT -->|"confidence < 0.9 (长尾/口语化)"| LLM["LLM 深判 + Nacos Prompt 热更新"]
        LLM -->|"超时/异常"| DEG["确定性规则降级兜底 (0 阻断主流程)"]
    end
```

### 2. 分布式混合优先级调度池与 XGBoost MLOps 闭环

```mermaid
flowchart TD
    MQ["MQ 待履约单据"] --> IDEM["Redis Set SADD 幂等校验 (入池异常立即 SREM 回滚)"]
    IDEM --> SCORE["混合打分: 0.8 × XGBoost优先级 + 0.2 × (1 - e^-等待/1h)<br/>AI 不可用自动降级纯等待分"]
    SCORE --> ZSET["按起止区域隔离 ZSet 调度池"]
    ZSET --> LOCK["定时分片 + Redisson 公平锁拉取 Top 20"]
    LOCK --> PACK["按 95% 安全载重/容积试算配载"]
    PACK -->|"装不下大单"| ROLLBACK["按原 Score 写回 ZSet (防丢单 & 防队头阻塞)"]
    PACK -->|"排程确认"| SNAP["特征快照落盘 MongoDB + 旁路 XGBoost 延误预警"]
    SNAP --> LABEL["履约完结回填真实 is_delayed 标签 → 离线重训与模型热切换"]
```

---

## 🏗️ 核心模块与工程细节

### 1. Function Calling 零幻觉同源查价
- **Python 侧**（[`src/supplychain_ai/billing/agent.py`](src/supplychain_ai/billing/agent.py)）：仅负责自然语言抽参、区域主数据标准化与缺参追问，绝不让大模型口算运价。
- **确定性计费引擎**（Python 镜像 [`src/supplychain_ai/billing/engine.py`](src/supplychain_ai/billing/engine.py) & Java 17 权威契约 [`java-billing-contract/.../TieredBillingEngine.java`](java-billing-contract/src/main/java/com/supplychain/billing/TieredBillingEngine.java)）：
  - 严格按 `同城 → 省内 → 经济区（江浙沪/京津冀/川渝/黑吉辽）→ 跨省兜底` 四级优先级匹配；
  - 模板注册时校验非经济区唯一性与经济区城市集合交集冲突；
  - 精确执行轻抛折算 `max(实重, 体积/轻抛系数)` 与分段精度舍入（`≤1kg` 按 `1kg`、`1~10kg` 保留 `0.1kg`、`10~100kg` 按 `0.5kg` 向上进位、`≥100kg` 取整）。

### 2. BERT + LLM 两级降本分类路由
- 见 [`src/supplychain_ai/classifier/two_stage_router.py`](src/supplychain_ai/classifier/two_stage_router.py)：
  - 置信度阈值 `0.90` 门控：高频常规品名本地毫秒级直出（零 Token 成本）；
  - 长尾口语化描述（如“露营小型压缩气罐”“给爸妈买的保健品”）自动升级 LLM 深判合规与品类；
  - 支持 Prompt 版本热切换及 LLM 超时确定性规则降级，并实时汇总拦截率与 Token 节省率。

### 3. 混合调度池与 XGBoost 离线重训闭环
- 见 [`src/supplychain_ai/dispatch/hybrid_pool.py`](src/supplychain_ai/dispatch/hybrid_pool.py)：
  - **防丢单幂等**：`SADD` 判重后若后续写队列失败，立即 `SREM` 回滚幂等标记；
  - **防饥饿与防阻塞**：融合指数等待分防止低优单长期饥饿；超容大单按**原始 Score**写回队列避免死锁队头；
  - **旁路预警 + MLOps 闭环**：排程特征快照落盘、旁路延误概率告警（不阻断建单）、履约回填真实 `is_delayed` 标签触发离线重训与模型版本热切换。

---

## 📁 仓库目录结构

```text
supplychain-ai-billing-router/
├── java-billing-contract/            # Java 17 权威四级计费引擎契约实现（双栈零幻觉边界）
├── src/supplychain_ai/
│   ├── models.py                     # Pydantic v2 严格跨语言 JSON 契约
│   ├── billing/                      # 四级计费引擎 + Function Calling 零幻觉查价 Agent
│   ├── classifier/                   # 本地 BERT 快路 + LLM 兜底两级降本路由与指标统计
│   ├── dispatch/                     # 幂等回滚 + ZSet 混合调度池 + 超容写回 + MLOps 闭环
│   └── api/app.py                    # FastAPI 服务入口
├── tests/                            # 覆盖零幻觉查价、降本路由、降级、防阻塞与 MLOps 闭环单测
├── Dockerfile & docker-compose.yml   # 容器化一键运行配置
└── pyproject.toml
```

---

## 🚀 快速开始（10 秒一键验证）

```bash
# 1. 安装依赖并运行全套自动化测试（零外部中间件/API Key 即可验证）
pip install -e .
python -m unittest discover -s tests -v

# 2. 启动本地 FastAPI 服务（默认端口 8001）
uvicorn supplychain_ai.api.app:app --reload --port 8001
# OpenAPI 交互文档：http://127.0.0.1:8001/docs
```

### API 快速体验

```bash
# 自然语言零幻觉查价（与表单计费 100% 同源）
curl -X POST http://127.0.0.1:8001/api/v1/billing/quote-nl \
  -H "Content-Type: application/json" \
  -d '{"query":"从上海发往北京 15.2kg 标准货运多少钱？"}'

# BERT + LLM 两级分类路由（常规品名零 Token，口语化长尾自动升级 LLM）
curl -X POST http://127.0.0.1:8001/api/v1/classifier/route \
  -H "Content-Type: application/json" \
  -d '{"item_text":"露营用的小型压缩气罐两瓶"}'

# 查看实时拦截率与 Token 降本指标
curl http://127.0.0.1:8001/api/v1/classifier/metrics
```

---

> **脱敏说明**：本仓库为个人结合过往企业级供应链计费与 AI 履约调度架构实践抽离重构的开源参考实现，不含任何前雇主商业源码、客户数据或专有模型权重。
