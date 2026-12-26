# Agent Harnessing in Python: companion code

| Path | What it shows |
| --- | --- |
| [`examples/01_minimal_harness.py`](examples/01_minimal_harness.py) | A harness from scratch: loop, tools, permissions, hooks, compaction, memory, budget, session log |
| [`examples/02_maf_basic.py`](examples/02_maf_basic.py) | Microsoft Agent Framework: typed tools, sessions, function middleware |
| [`examples/03_maf_harness.py`](examples/03_maf_harness.py) | MAF `create_harness_agent`: todos, approvals, compaction |
| [`examples/04_hermes_basic.py`](examples/04_hermes_basic.py) | Hermes Agent as a library: custom tool, toolsets, multi-turn |
| [`examples/05_openharness_basic.py`](examples/05_openharness_basic.py) | OpenHarness engine: custom tool, built-in tools, permission modes |
| [`examples/06_langgraph_basic.py`](examples/06_langgraph_basic.py) | LangGraph: `create_agent`, human-in-the-loop middleware, checkpointer |
| [`examples/07_langgraph_harness.py`](examples/07_langgraph_harness.py) | LangGraph as a harness: todos, approval, policy gate, summarisation, call limits, completion check |
| [`examples/08_deepagents_harness.py`](examples/08_deepagents_harness.py) | LangChain Deep Agents: default stack vs what you add, virtual filesystem, sub-agent policy |
| [`examples/09_google_adk_basic.py`](examples/09_google_adk_basic.py) | Google ADK: `require_confirmation`, callbacks, runner and sessions |
| [`examples/10_google_adk_harness.py`](examples/10_google_adk_harness.py) | Google ADK as a harness: callbacks, `require_confirmation`, `App` compaction (Gemini) |
| [`examples/11_openai_agents_sdk_basic.py`](examples/11_openai_agents_sdk_basic.py) | OpenAI Agents SDK: `needs_approval`, `RunState`, sessions, hooks |
| [`examples/12_openai_agents_harness.py`](examples/12_openai_agents_harness.py) | OpenAI Agents SDK as a harness: tool guardrails, `needs_approval`, compaction session |
| [`examples/13_pydanticai_basic.py`](examples/13_pydanticai_basic.py) | PydanticAI: deferred tool approval, hooks, usage limits |
| [`examples/14_pydanticai_harness.py`](examples/14_pydanticai_harness.py) | PydanticAI as a harness: capabilities from core and `pydantic-ai-harness` |
| [`examples/15_claude_agent_sdk_harness.py`](examples/15_claude_agent_sdk_harness.py) | Claude Agent SDK: Claude Code's harness (TodoWrite, hooks, compaction) from Python (Claude model) |
| [`handson/`](handson/) | Hands-on: a governed Revenue-Operations analyst (MAF harness) |

## Setup

```bash
# Main environment (Python 3.10-3.13)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env

# Hermes Agent: separate Python 3.14 env (needs git + uv)
./scripts/setup_hermes.sh
```

Each extra framework comes as a pair, a basic agent first and a harness second. The basic agents (06, 09, 11, 13) all run the same "support desk" scenario (a read-only `get_order` tool, a gated `refund_order` tool, a scripted approver, an audit hook, a step budget, two turns of memory), so the frameworks can be compared line by line. The harnesses (07, 10, 12, 14) assemble every layer on the SRE on-call task from example 03. LangChain Deep Agents (08) and the Claude Agent SDK (15) are already harnesses, so they only have the harness example. Each one needs its own virtual environment because their dependency pins conflict; the pinned versions are in [`requirements-frameworks/`](requirements-frameworks/):

```bash
./scripts/setup_frameworks.sh              # all six (several GB), or: ./scripts/setup_frameworks.sh langgraph
```

## Run

```bash
python examples/01_minimal_harness.py
python examples/02_maf_basic.py
python examples/03_maf_harness.py
.venv-hermes/bin/python examples/04_hermes_basic.py
python examples/05_openharness_basic.py

# Extra frameworks: each in its own venv (Windows: .venvs/<name>/Scripts/python.exe)
# basic agent first, then the harness, framework by framework
.venvs/langgraph/bin/python examples/06_langgraph_basic.py
.venvs/langgraph/bin/python examples/07_langgraph_harness.py
.venvs/deepagents/bin/python examples/08_deepagents_harness.py          # harness only
.venvs/google-adk/bin/python examples/09_google_adk_basic.py            # needs GEMINI_API_KEY
.venvs/google-adk/bin/python examples/10_google_adk_harness.py          # needs GEMINI_API_KEY
.venvs/openai-agents/bin/python examples/11_openai_agents_sdk_basic.py
.venvs/openai-agents/bin/python examples/12_openai_agents_harness.py
.venvs/pydanticai/bin/python examples/13_pydanticai_basic.py
.venvs/pydanticai/bin/python examples/14_pydanticai_harness.py
.venvs/claude-agent-sdk/bin/python examples/15_claude_agent_sdk_harness.py   # harness only; needs Claude credentials

python handson/run_handson.py                # full scenario, scripted approver
python handson/run_handson.py --interactive  # approve goodwill credits yourself
pytest handson/tests -q                      # guardrail tests, no LLM calls
```

The OpenHarness CLI also works with OpenAI:

```bash
export OPENAI_API_KEY=sk-...
oh -p "Explain this repo in 3 bullets" --api-format openai \
   --base-url https://api.openai.com/v1 -m gpt-4o --permission-mode plan
```

## Hands-on layout

```
handson/
  seed_data.py                 deterministic SQLite DB (NimbusCloud sales, tickets, credits)
  revops/tools.py              describe_schema, run_sql (read-only), issue_credit (gated), save_report (verified)
  revops/guardrails.py         sql_guard + audit_trail middleware, approval tiers
  revops/agent.py              create_harness_agent wiring + completion check
  skills/revenue-variance-analysis/SKILL.md
  run_handson.py               baseline -> harnessed run -> red team -> inspection
  tests/test_guardrails.py
```

Tested 11 December 2026: `agent-framework-core` 1.27.0, `agent-framework-openai` 1.18.2,
`openharness-ai` 0.1.9, `hermes-agent` @ `127b3d4`.

Extra frameworks tested 25 December 2026 (Windows 11, Python 3.12): `langgraph` 1.3.6, `openai-agents` 0.30.0, `google-adk` 2.17.1,
`pydantic-ai-slim` 2.84.0 with `pydantic-ai-harness` 1.0.0, `deepagents` 0.7.56, `claude-agent-sdk` 0.2.205.

Credentials go in `.env`: `OPENAI_API_KEY`; `GEMINI_API_KEY` (Google ADK); the Claude Agent SDK example (15) uses `AWS_BEARER_TOKEN_BEDROCK` and `AWS_REGION` (Amazon Bedrock) from the same file;
`ANTHROPIC_API_KEY` or an existing Claude Code login should also work but are untested.
