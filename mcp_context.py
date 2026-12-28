"""An exercise-scoped MCP server for context and public checks."""
import sys

from mcp.server.fastmcp import FastMCP

from evaluator import TASKS, score


def make_server(scope):
    # Create an MCP server that serves only the task named by scope.
    server = FastMCP("Scoped delivery context")

    def task_for(task_id):
        # Return the task, or raise if it is outside this session's scope.
        if scope != task_id:
            raise ValueError("This MCP session is scoped to one task")
        return TASKS[task_id]

    @server.tool()
    def get_contract(task_id: str) -> dict:
        """Read the specification for this session's current issue."""
        task = task_for(task_id)
        return {"signature": task["signature"], "contract": task["contract"]}

    @server.tool()
    def run_public_checks(task_id: str, candidate: str) -> dict:
        """Return only public example checks. Held-out tests are separate."""
        return score(task_for(task_id), candidate, "public")

    return server


if __name__ == "__main__":
    make_server(sys.argv[1]).run(transport="stdio")
