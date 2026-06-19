# Deal Hunter Agents

Autonomous multi-agent system that scans RSS deal feeds, estimates the true market value of products via an ensemble of models, and sends a Pushover notification when a genuine bargain is found.

## How it works

```
RSS Feeds → Scanner Agent → Ensemble Agent → Planning Agent → Messaging Agent → Phone
```

1. **Scanner Agent** (`gpt-4o-mini`) — fetches the latest deals from DealNews RSS feeds, filters out duplicates already seen in memory, and uses structured outputs to return the 5 most promising deals with clear prices.

2. **Ensemble Agent** — estimates the true market value of each product by combining three independent signals:
   - **Frontier Agent** (`gpt-5.1`, RAG) — retrieves 5 similar products from a ChromaDB vector store and asks the frontier model to price the item in context (80% weight).
   - **Specialist Agent** (fine-tuned LLM on Modal) — calls a remotely-deployed fine-tuned price predictor (10% weight).
   - **Neural Network Agent** (local `.pth`) — runs inference on a locally-stored deep neural network (10% weight).
   - A **Preprocessor** (configurable, defaults to `ollama/llama3.2`) rewrites each deal description before it is priced.

3. **Planning Agent** — orchestrates the above, sorts opportunities by discount (`estimate − price`), and triggers the Messaging Agent only when the best deal exceeds **$50 in estimated savings**.

4. **Messaging Agent** (`claude-sonnet-4-5` via LiteLLM + Pushover) — crafts a short, exciting notification and sends it to your phone.

Memory is persisted in `memory.json` so previously seen deals are skipped on the next run.

## Requirements

- Python ≥ 3.11
- API keys: OpenAI, Anthropic, [Pushover](https://pushover.net)
- Modal account (for the remote Specialist Agent)
- Optional: Ollama running locally for the preprocessor

## Setup

```bash
# 1. Install dependencies
pip install -e .

# 2. Configure secrets
cp .env.example .env
# Edit .env with your API keys

# 3. Run once
python deal_agent_framework.py
```

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Used by ScannerAgent and FrontierAgent |
| `ANTHROPIC_API_KEY` | Yes | Used by MessagingAgent via LiteLLM |
| `PUSHOVER_USER` | Yes | Your Pushover user key |
| `PUSHOVER_TOKEN` | Yes | Your Pushover app token |
| `PRICER_PREPROCESSOR_MODEL` | No | LiteLLM model string for the preprocessor (default: `ollama/llama3.2`) |

## Project structure

```
deal_agent_framework.py   # Entry point and DealAgentFramework class
agents/
  deals.py                # Pydantic models: ScrapedDeal, Deal, Opportunity; RSS scraping
  agent.py                # Base Agent class with coloured logging
  planning_agent.py       # Orchestrator
  scanner_agent.py        # RSS scraping + GPT-based deal selection
  ensemble_agent.py       # Combines the three pricers
  frontier_agent.py       # RAG + frontier LLM pricer
  specialist_agent.py     # Remote fine-tuned model on Modal
  neural_network_agent.py # Local DNN inference
  deep_neural_network.py  # PyTorch model definition
  preprocessor.py         # LLM description rewriter
  messaging_agent.py      # Claude + Pushover notifications
  evaluator.py            # Offline evaluation helpers
products_vectorstore/     # ChromaDB embeddings for similar-product lookup
memory.json               # Seen opportunities (persisted between runs)
deep_neural_network.pth   # Trained neural network weights
```

## Resetting memory

```python
from deal_agent_framework import DealAgentFramework
DealAgentFramework.reset_memory()   # keeps only the first 2 entries
```

## Visualising the vector store

```python
from deal_agent_framework import DealAgentFramework
docs, vectors, colors = DealAgentFramework.get_plot_data()
# vectors is a (N, 3) t-SNE reduction; colors maps to 8 product categories
```
