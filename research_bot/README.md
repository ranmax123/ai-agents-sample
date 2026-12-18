# Research Bot

Multi-agent research system with specialized roles, extended with Temporal's durable execution.

*Adapted from [OpenAI Agents SDK research bot](https://github.com/openai/openai-agents-python/tree/main/examples/research_bot)*

## Architecture

The flow is:

1. User enters their research topic
2. `planner_agent` comes up with a plan to search the web for information. The plan is a list of search queries, with a search term and a reason for each query.
3. For each search item, we run a `search_agent`, which uses the Web Search tool to search for that term and summarize the results. These all run in parallel.
4. Finally, the `writer_agent` receives the search summaries, and creates a written report.

## Running the Example

### Prerequisites

- Python 3.11+
- [Temporal CLI](https://docs.temporal.io/cli) (for a local dev server), e.g. `winget install Temporal.TemporalCLI` or `brew install temporal`
- An OpenAI API key

### 1. Install dependencies

From the `research_bot` folder:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

Create `research_bot/.env`:
```
OPENAI_API_KEY=sk-...
```
(or export `OPENAI_API_KEY` in the shell running the worker).

### 3. Start the Temporal dev server (terminal 1)

```bash
temporal server start-dev
```
It listens on `localhost:7233`; the web UI is at http://localhost:8233.

### 4. Start the worker (terminal 2)

The scripts use package-relative imports, so run them as modules from the **parent** folder (`ai-agents-sample`), not from inside `research_bot`:
```bash
cd ..
python -m research_bot.run_worker
```

### 5. Run the research workflow (terminal 3)

```bash
cd ..
python -m research_bot.run_research_workflow
```

The research topic is hardcoded in `run_research_workflow.py`; edit it to research something else. The workflow ID is fixed (`research-workflow`), so wait for a running workflow to finish before starting another, or change the `id`.

## Suggested Improvements

If you're building your own research bot, some ideas to add to this are:

1. Retrieval: Add support for fetching relevant information from a vector store. You could use the File Search tool for this.
2. Image and file upload: Allow users to attach PDFs or other files, as baseline context for the research.
3. More planning and thinking: Models often produce better results given more time to think. Improve the planning process to come up with a better plan, and add an evaluation step so that the model can choose to improve its results, search for more stuff, etc.
4. Code execution: Allow running code, which is useful for data analysis.