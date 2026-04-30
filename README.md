# chrono

MCP server that logs hours to Odoo from Claude Desktop.

## Prerequisites

- Python 3.11+
- An Odoo instance with API key access (Settings → Technical → API Keys)

## Setup

```bash
cp .env.example .env
```

Edit `.env` and fill in:

```
ODOO_URL=https://your-odoo.example.com
ODOO_USER=your@email.com
ODOO_API_KEY=your-api-key-here
```

## Install

```bash
pip install -e .[dev]
```

## Run (standalone)

```bash
python -m chrono
```

## Claude Desktop config

Copy the block from `mcp-config.example.json` into your Claude Desktop config file (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS) and fill in your credentials.

The server reads `ODOO_URL`, `ODOO_USER`, and `ODOO_API_KEY` from the env block — no `.env` file is loaded when running under Claude Desktop.

## Tools

| Tool | Description |
|------|-------------|
| `get_projects` | List active Odoo projects visible to the configured user |
| `get_tasks` | List tasks for a given project ID |
| `create_task` | Get or create a task by name on a project (idempotent) |
| `log_hours` | Create a timesheet entry for today with explicit hours |
| `close_session` | Log hours for the active session and reset session state; auto-detects duration |
| `log_from_branch` | Read the git log of the current directory, group conventional commits, and log one entry per conceptual group |
