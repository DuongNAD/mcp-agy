"""Tests for what a long AGY run needs from this server.

Each class holds one behaviour that was measured failing against a real `agy` 1.3.2 run on
gemini-4-argon before it was fixed: a reply too long for one stdout line, a cut-off run reported
as a success, a workspace nobody could look at while a job held it, and a finished result that
did not outlive the temp directory. Where the shape of an event matters, the fixture is a copy of
what the real CLI printed.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import patch

import pytest

from mcp_agy.core import cli_backend
from mcp_agy.core import jobs
from mcp_agy.core.cli_backend import SubprocessCLIBackend
from mcp_agy.core.jobs import COMPLETED_JOB_TTL_SECONDS, JobManager, reset_job_manager
from mcp_agy.core.models import (
    BackendType,
    DiffResult,
    ExecutionRequest,
    TaskExecutionResult,
    TestRunResult,
)
from mcp_agy.server import create_mcp_server
from mcp_agy.utils.process import SubprocessOutcome, stream_subprocess_lines
from mcp_agy.utils.workspace import WorkspaceLockManager, WorkspaceLockTimeoutError


@pytest.fixture(autouse=True)
def _clean_job_registry(tmp_path, monkeypatch):
    marker_d = tmp_path / "mcp_agy_jobs"
    marker_d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MCP_AGY_JOB_MARKER_DIR", str(marker_d))
    reset_job_manager()
    yield
    reset_job_manager()


def _payload(call_res: Any) -> Dict[str, Any]:
    return json.loads(call_res.content[0].text)


def _result_line(**fields: Any) -> str:
    return json.dumps({"event": "result", "result": fields})


def _step_line(**fields: Any) -> str:
    return json.dumps({"event": "step_update", "step_update": fields})


async def _run_events(lines: List[str], timeout_seconds: int = 60, mode: str = "accept-edits"):
    """Run the real backend over a scripted stream, with no process and no workspace."""

    async def _stream(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        for line in lines:
            yield line

    backend = SubprocessCLIBackend(executable_path="C:/fake/agy.exe")
    with patch.object(backend, "is_available", return_value=True), patch(
        "mcp_agy.core.cli_backend.stream_subprocess_lines", side_effect=_stream
    ):
        return await backend.execute_task(
            workspace_path="E:/repo",
            prompt="p",
            mode=mode,
            timeout_seconds=timeout_seconds,
        )


def _request(timeout_seconds: int = 30) -> ExecutionRequest:
    return ExecutionRequest(
        prompt="p",
        auto_approve=False,
        timeout_seconds=timeout_seconds,
        backend_preference=BackendType.CLI,
    )


def _backend_running(script: str) -> SubprocessCLIBackend:
    """A real backend whose `agy` is a real process running `script`."""
    backend = SubprocessCLIBackend(executable_path="C:/fake/agy.exe")
    backend.is_available = lambda: True  # type: ignore[method-assign]
    backend._build_command = lambda **_: [sys.executable, "-c", script]  # type: ignore[method-assign]
    return backend


class TestLongOutputLines:
    """agy puts a run's whole reply on one `result` line, so reply length is line length."""

    async def test_a_line_over_asyncios_default_limit_is_read_whole(self):
        script = "print('x' * 200_000)\nprint('after')"
        lines = [
            line
            async for line in stream_subprocess_lines(
                [sys.executable, "-c", script], timeout_seconds=30.0
            )
        ]
        assert [len(line) for line in lines] == [200_000, 5]

    @pytest.mark.parametrize("size", [70_000, 400_000])
    async def test_a_reply_over_64_kib_survives_to_the_result(self, size):
        """Before the fix: status 'error', response '', after a run that had succeeded."""
        line = _result_line(status="SUCCESS", response="x" * size, usage={"total_tokens": 1})
        script = f"import sys\nsys.stdout.write({line!r} + chr(10))"

        result = await _backend_running(script).execute(_request())

        assert result.status == "success"
        assert len(result.response_text) == size

    async def test_a_line_past_the_limit_costs_that_line_not_the_run(self):
        script = "print('x' * 5000, flush=True)\nprint('after', flush=True)"
        outcome = SubprocessOutcome()

        lines = [
            line
            async for line in stream_subprocess_lines(
                [sys.executable, "-c", script],
                timeout_seconds=30.0,
                outcome=outcome,
                line_limit=1024,
            )
        ]

        assert lines[-1] == "after", "the stream must carry on past the unreadable line"
        assert outcome.oversized_lines >= 1
        assert outcome.returncode == 0, "the child must be left to finish, not killed"


class TestFinishedReason:
    """`finished_reason` is the only sign that a turn ended early."""

    async def test_print_timeout_is_a_timeout_even_though_agy_says_success(self):
        """Verbatim from a real run: status SUCCESS, exit 0, nothing else amiss."""
        result = await _run_events(
            [
                _result_line(
                    conversation_id="e2eaa801",
                    status="SUCCESS",
                    response="",
                    duration_seconds=0,
                    num_turns=1,
                    finished_reason="print_timeout",
                )
            ],
            timeout_seconds=10,
        )
        assert result.status == "timeout"
        assert "10s" in result.error_details
        assert result.conversation_id == "e2eaa801", "the run has to stay resumable"

    async def test_a_partial_response_is_kept(self):
        result = await _run_events(
            [_result_line(status="SUCCESS", response="half", finished_reason="print_timeout")]
        )
        assert result.status == "timeout"
        assert result.response == "half"

    async def test_an_empty_result_does_not_erase_what_already_streamed(self):
        result = await _run_events(
            [
                _step_line(step_type="agent_response", state="ACTIVE", text_delta="streamed "),
                _step_line(step_type="agent_response", state="ACTIVE", text_delta="so far"),
                _result_line(status="SUCCESS", response="", finished_reason="print_timeout"),
            ]
        )
        assert result.response == "streamed so far"

    async def test_interrupted_keeps_the_reason_agy_gave(self):
        result = await _run_events(
            [_result_line(status="ERROR", response="", error="interrupted", finished_reason="interrupted")]
        )
        assert result.status == "error"
        assert result.error_details == "interrupted"

    async def test_a_reason_this_server_has_never_seen_is_not_a_success(self):
        """The CLI omits the field on a normal finish, so any value means the turn was cut short."""
        result = await _run_events(
            [_result_line(status="SUCCESS", response="half", finished_reason="max_turns")]
        )
        assert result.status == "error"
        assert "max_turns" in result.error_details

    async def test_a_normal_finish_has_no_reason_and_stays_a_success(self):
        result = await _run_events([_result_line(status="SUCCESS", response="done")])
        assert result.status == "success"
        assert result.error_details is None


class TestStopGrace:
    """agy gets to stop itself first, because only agy can hand back what it has."""

    def test_agy_is_told_the_limit_and_the_server_kills_only_later(self):
        backend = SubprocessCLIBackend(executable_path="C:/fake/agy.exe")
        with patch.object(backend, "is_available", return_value=True), patch.object(
            SubprocessCLIBackend, "executable_path", "C:/fake/agy.exe"
        ):
            cmd = backend._build_command(prompt="p", timeout_seconds=600)
        assert cmd[cmd.index("--print-timeout") + 1] == "600s"

    async def test_the_kill_deadline_is_past_the_limit_given_to_agy(self):
        seen: Dict[str, Any] = {}

        async def _stream(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
            seen.update(kwargs)
            yield _result_line(status="SUCCESS", response="ok")

        backend = SubprocessCLIBackend(executable_path="C:/fake/agy.exe")
        with patch.object(backend, "is_available", return_value=True), patch(
            "mcp_agy.core.cli_backend.stream_subprocess_lines", side_effect=_stream
        ):
            await backend.execute_task(workspace_path="E:/repo", prompt="p", timeout_seconds=600)

        assert seen["timeout_seconds"] == 600 + cli_backend.AGY_STOP_GRACE_SECONDS

    async def test_a_run_that_stops_itself_late_is_not_killed_first(self):
        """agy's clock starts after spawn, so it stops a little past the limit by the server's."""
        line = _result_line(status="SUCCESS", response="partial", finished_reason="print_timeout")
        script = f"import sys, time\ntime.sleep(1.5)\nsys.stdout.write({line!r} + chr(10))"

        result = await _backend_running(script).execute(_request(timeout_seconds=1))

        assert result.status == "timeout"
        assert result.response_text == "partial"

    async def test_an_agy_that_ignores_its_limit_is_still_killed(self, monkeypatch):
        monkeypatch.setattr(cli_backend, "AGY_STOP_GRACE_SECONDS", 0.2)

        result = await _backend_running("import time\ntime.sleep(60)").execute(
            _request(timeout_seconds=1)
        )

        assert result.status == "timeout"
        assert result.duration_seconds < 10


class TestRunTelemetry:
    async def test_a_killed_run_reports_every_step_it_paid_for(self):
        """Figures from a real run. Steps carry their own usage; only `result` carries the total."""
        steps = [
            _step_line(
                step_type="agent_response",
                state="DONE",
                usage={"input_tokens": 16885, "output_tokens": 438, "thinking_tokens": 281, "total_tokens": 17323},
            ),
            _step_line(
                step_type="agent_response",
                state="DONE",
                usage={"input_tokens": 2597, "output_tokens": 11, "thinking_tokens": 6, "cache_read_tokens": 14831, "total_tokens": 2608},
            ),
        ]

        async def _stream(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
            for line in steps:
                yield line
            raise asyncio.TimeoutError()

        backend = SubprocessCLIBackend(executable_path="C:/fake/agy.exe")
        with patch.object(backend, "is_available", return_value=True), patch(
            "mcp_agy.core.cli_backend.stream_subprocess_lines", side_effect=_stream
        ):
            result = await backend.execute_task(workspace_path="E:/repo", prompt="p")

        assert result.status == "timeout"
        assert result.tokens_used.input_tokens == 19482
        assert result.tokens_used.output_tokens == 449
        assert result.tokens_used.thinking_tokens == 287
        assert result.tokens_used.cache_read_tokens == 14831

    async def test_the_result_total_replaces_the_sum_of_steps(self):
        result = await _run_events(
            [
                _step_line(step_type="agent_response", state="DONE", usage={"total_tokens": 10}),
                _step_line(step_type="agent_response", state="DONE", usage={"total_tokens": 10}),
                _result_line(status="SUCCESS", response="ok", usage={"total_tokens": 99}),
            ]
        )
        assert result.tokens_used.total_tokens == 99

    @pytest.mark.parametrize("tool", ["write_file", "edit_file"])
    async def test_the_tool_names_the_stream_really_uses_count_as_edits(self, tool):
        result = await _run_events(
            [
                _step_line(
                    step_type="tool",
                    state="ACTIVE",
                    tool_name=tool,
                    tool_info={"name": tool, "parameters": {"Path": "E:/repo/src/auth.py"}},
                ),
                _result_line(status="SUCCESS", response="ok"),
            ]
        )
        assert result.modified_files == ["src/auth.py"]

    async def test_agys_own_plan_is_not_a_workspace_change(self):
        """A read-only plan run writes implementation_plan.md here; the workspace is untouched."""
        target = "/Users/x/.gemini/antigravity-cli/brain/4d7f1bd5/implementation_plan.md"
        result = await _run_events(
            [
                _step_line(
                    step_type="tool",
                    state="ACTIVE",
                    tool_name="write_file",
                    tool_info={"name": "write_file", "parameters": {"Path": target}},
                ),
                _result_line(status="SUCCESS", response="ok"),
            ],
            mode="plan",
        )
        assert result.modified_files == []


class _HeldJob:
    """A backend executor that holds the workspace until the test lets go."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()

    async def __call__(self, **_: Any) -> TaskExecutionResult:
        self.started.set()
        await self.release.wait()
        return TaskExecutionResult(status="success", response="done")


@pytest.mark.anyio
class TestWorkspaceHeldByAJob:
    """A write job holds its workspace for hours. Nothing else may hang on it for that long."""

    async def test_diff_answers_during_a_write_job_and_says_it_is_in_progress(
        self, client_factory, git_workspace
    ):
        job = _HeldJob()

        async def _diff(workspace_path: str) -> DiffResult:
            return DiffResult(status="success", summary=f"diff of {workspace_path}")

        server = create_mcp_server(backend_executor=job, diff_executor=_diff)
        async with client_factory(server) as session:
            await session.call_tool(
                "agy_start_task", {"workspace_path": str(git_workspace), "prompt": "go"}
            )
            await asyncio.wait_for(job.started.wait(), timeout=5.0)

            during = _payload(
                await asyncio.wait_for(
                    session.call_tool("agy_get_diff", {"workspace_path": str(git_workspace)}),
                    timeout=5.0,
                )
            )
            assert during["status"] == "success"
            assert during["workspace_busy"] is True

            job.release.set()
            await session.call_tool("agy_wait", {"wait_seconds": 5})

            after = _payload(
                await session.call_tool("agy_get_diff", {"workspace_path": str(git_workspace)})
            )
            assert after["workspace_busy"] is False

    async def test_diff_is_not_busy_for_a_read_only_job(self, client_factory, git_workspace):
        job = _HeldJob()

        async def _diff(workspace_path: str) -> DiffResult:
            return DiffResult(status="success")

        server = create_mcp_server(backend_executor=job, diff_executor=_diff)
        async with client_factory(server) as session:
            await session.call_tool(
                "agy_start_task",
                {"workspace_path": str(git_workspace), "prompt": "look", "mode": "plan"},
            )
            await asyncio.wait_for(job.started.wait(), timeout=5.0)
            during = _payload(
                await session.call_tool("agy_get_diff", {"workspace_path": str(git_workspace)})
            )
            assert during["workspace_busy"] is False
            job.release.set()
            await session.call_tool("agy_wait", {"wait_seconds": 5})

    async def test_tests_answer_busy_at_once_and_run_nothing(
        self, client_factory, git_workspace, monkeypatch
    ):
        # By sys.modules: `mcp_agy.server` as an attribute is the FastMCP instance, not the module.
        monkeypatch.setattr(sys.modules["mcp_agy.server"], "TEST_LOCK_WAIT_SECONDS", 0.05)
        job = _HeldJob()
        test_runs: List[str] = []

        async def _tests(workspace_path: str, test_command: str, timeout_seconds: int) -> TestRunResult:
            test_runs.append(workspace_path)
            return TestRunResult(status="passed")

        server = create_mcp_server(backend_executor=job, test_executor=_tests)
        async with client_factory(server) as session:
            await session.call_tool(
                "agy_start_task", {"workspace_path": str(git_workspace), "prompt": "go"}
            )
            await asyncio.wait_for(job.started.wait(), timeout=5.0)

            during = _payload(
                await asyncio.wait_for(
                    session.call_tool("agy_run_tests", {"workspace_path": str(git_workspace)}),
                    timeout=5.0,
                )
            )
            assert during["status"] == "busy"
            assert test_runs == [], "tests must not run against a workspace mid-edit"

            job.release.set()
            await session.call_tool("agy_wait", {"wait_seconds": 5})

            after = _payload(
                await session.call_tool("agy_run_tests", {"workspace_path": str(git_workspace)})
            )
            assert after["status"] == "passed"
            assert len(test_runs) == 1

    async def test_a_brief_hold_is_waited_out(self, client_factory, git_workspace):
        """Two neighbouring calls must not turn into a spurious 'busy'."""

        async def _tests(workspace_path: str, test_command: str, timeout_seconds: int) -> TestRunResult:
            await asyncio.sleep(0.05)
            return TestRunResult(status="passed")

        server = create_mcp_server(test_executor=_tests)
        async with client_factory(server) as session:
            args = {"workspace_path": str(git_workspace)}
            first, second = await asyncio.gather(
                session.call_tool("agy_run_tests", args),
                session.call_tool("agy_run_tests", args),
            )
        assert _payload(first)["status"] == "passed"
        assert _payload(second)["status"] == "passed"


class TestTimedOutWriter:
    async def test_readers_queued_behind_it_are_released(self, tmp_path):
        """agy_run_tests times out on the lock in production now, so this path has to be clean.

        Without the notify, a reader queued behind the writer stays parked after the writer
        gives up, until something unrelated happens to wake it.
        """
        manager = WorkspaceLockManager()

        async def _writer() -> None:
            async with manager.lock(tmp_path, timeout=0.1):
                pass

        async def _late_reader() -> None:
            async with manager.lock(tmp_path, shared=True):
                pass

        async with manager.lock(tmp_path, shared=True):
            writer = asyncio.create_task(_writer())
            await asyncio.sleep(0.02)
            reader = asyncio.create_task(_late_reader())

            with pytest.raises(WorkspaceLockTimeoutError):
                await writer
            await asyncio.wait_for(reader, timeout=2.0)


class TestJobRecords:
    """A result has to still be there when someone comes back for it."""

    def test_records_default_to_a_state_directory_not_temp(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MCP_AGY_JOB_MARKER_DIR")
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))

        assert jobs._marker_dir() == tmp_path / "state" / "mcp-agy" / "jobs"
        assert jobs._marker_dir().is_dir()

    def test_an_unusable_home_falls_back_to_temp(self, tmp_path, monkeypatch):
        blocker = tmp_path / "a-file"
        blocker.write_text("not a directory", encoding="utf-8")
        monkeypatch.delenv("MCP_AGY_JOB_MARKER_DIR")
        monkeypatch.setenv("XDG_STATE_HOME", str(blocker))
        monkeypatch.setenv("LOCALAPPDATA", str(blocker))
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

        assert jobs._marker_dir() == tmp_path / "mcp_agy_jobs"

    async def test_a_result_a_day_old_is_still_collected(self):
        manager = JobManager()

        async def _instant() -> TaskExecutionResult:
            return TaskExecutionResult(status="success", response="overnight")

        job = manager.start(_instant, kind="task", workspace_path="E:/ws", prompt="p")
        assert job.task is not None
        await job.task

        result_file = Path(job.done_marker_path).with_name(f"{job.job_id}.result.json")
        data = json.loads(result_file.read_text(encoding="utf-8"))
        data["finished_at"] = time.time() - 24 * 3600.0
        result_file.write_text(json.dumps(data), encoding="utf-8")

        recovered = JobManager().get(job.job_id)

        assert recovered is not None
        assert recovered.result.response == "overnight"

    async def test_expired_records_of_other_processes_are_swept(self):
        directory = jobs._marker_dir()
        stale_id = "11111111-2222-3333-4444-555555555555"
        fresh_id = "66666666-7777-8888-9999-000000000000"
        expired = [directory / f"{stale_id}.done", directory / f"{stale_id}.result.json"]
        kept = [directory / f"{fresh_id}.result.json", directory / "notes.done"]
        old = time.time() - COMPLETED_JOB_TTL_SECONDS - 60.0
        for path in expired + kept:
            path.write_text("{}", encoding="utf-8")
        for path in [*expired, directory / "notes.done"]:
            os.utime(path, (old, old))

        JobManager()._prune()

        assert not any(path.exists() for path in expired)
        assert all(path.exists() for path in kept), "only this module's own, expired files go"
