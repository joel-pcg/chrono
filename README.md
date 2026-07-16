# chrono

MCP server that logs hours to Odoo from Claude Code or Claude Desktop. Tell Claude what you worked on and it figures out the task, checks what's already logged, and registers the time — no copy-pasting IDs.

## Prerequisites

- Python 3.11+
- An Odoo instance with API key access (Settings → Technical → API Keys)

## Setup

```bash
git clone https://github.com/joel-pcg/chrono
cd chrono
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Copy and fill in your credentials:

```bash
cp .env.example .env
```

```env
ODOO_URL=https://your-odoo.example.com
ODOO_DB=your-database-name
ODOO_USER=your@email.com
ODOO_API_KEY=your-api-key-here
```

## Install as a Claude Code plugin (recommended)

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). Inside Claude Code:

```
/plugin marketplace add joel-pcg/chrono
/plugin install chrono@chrono-marketplace
```

The plugin runs the server with `uvx` directly from this repo — no clone or venv needed. Set your credentials as environment variables in your shell profile (the plugin expands them at launch):

```bash
export ODOO_URL=https://your-odoo.example.com
export ODOO_DB=your-database-name
export ODOO_USER=your@email.com
export ODOO_API_KEY=your-api-key-here
```

## Claude Code config (manual, without plugin)

Add this to your `~/.claude.json` under `mcpServers`:

```json
{
  "mcpServers": {
    "chrono": {
      "type": "stdio",
      "command": "/path/to/chrono/.venv/bin/chrono",
      "args": [],
      "cwd": "/path/to/chrono"
    }
  }
}
```

The server loads `.env` automatically from `cwd`.

## Claude Desktop config

Copy the block from `mcp-config.example.json` into your Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS) and fill in your credentials directly in the `env` block.

## Tools

| Tool | Description |
|------|-------------|
| `get_projects` | List active Odoo projects visible to you |
| `get_tasks` | List tasks for a given project |
| `get_task_detail` | Get task metadata: description, stage, assignees, project |
| `get_task_hours` | Full timesheet history for a task with total hours |
| `get_my_tasks` | List all tasks assigned to you across all projects |
| `get_subtasks` | Show a task's parent and its direct subtasks (see the hierarchy before reparenting or deleting) |
| `create_task` | Get or create a task by name on a project (idempotent) |
| `update_task_description` | Overwrite a task's description (empty string clears it) |
| `set_parent_task` | Set or clear a task's parent — reparent a subtask, or detach it to top-level with `parent_id=None` |
| `update_task_stage` | Move a task to a named stage (To Do / En Proceso / Code Review / Testing / Delivery). Stage name match is global and language-sensitive |
| `delete_task` | Permanently delete a task (Odoo `unlink`). Guarded: refuses a task that has subtasks unless `cascade=True` |
| `log_hours` | Create a timesheet entry for today with explicit hours |
| `log_from_branch` | Read git log, group conventional commits, and log one entry per conceptual group. Omit `project_id`/`task_id` to auto-suggest from branch name first |
| `suggest_task_from_branch` | Rank your assigned tasks by similarity to the current branch name and recent commits |
| `close_session` | Log hours for the active timed session and reset it |

## Typical workflow

```
# Check what you're assigned to
get_projects → get_tasks

# Before logging, see if hours are already registered
get_task_hours(task_id: 12345)

# Log hours with explicit task
log_hours(project_id: 690, task_id: 12345, hours: 2, description: "...")

# Or let chrono figure out the task from your git branch
log_from_branch()
# → returns candidates for confirmation
log_from_branch(project_id: 690, task_id: 12345)
# → logs after you confirm
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

186 tests, ~94% coverage.
