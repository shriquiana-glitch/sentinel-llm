import json
import threading
from pathlib import Path

import pytest
from pydantic import JsonValue

from sentinel_llm.application.cache import ExpiringLRU
from sentinel_llm.application.chat import GatewayError
from sentinel_llm.application.tool_safety import inspect_frames, inspect_message
from sentinel_llm.domain.privacy import Privacy
from sentinel_llm.infrastructure.vector_cache import SharedEmbeddings


def test_lru_uses_recency_but_never_extends_ttl() -> None:
    now = 0.0
    cache = ExpiringLRU[str](2, lambda: now)
    cache.put("a", "A", 2)
    cache.put("b", "B", 10)
    now = 1
    assert cache.get("a") == "A"
    cache.put("c", "C", 10)
    assert cache.get("b") is None
    now = 2
    assert cache.get("a") is None
    assert cache.get("c") == "C"
    disabled = ExpiringLRU[str](0)
    disabled.put("a", "A", 10)
    assert disabled.get("a") is None


async def test_inference_runs_off_event_loop() -> None:
    loop_thread = threading.get_ident()

    class Probe:
        dimension = 1

        def encode(self, text: str) -> list[float]:
            assert threading.get_ident() != loop_thread
            return [float(len(text))]

    assert await SharedEmbeddings(Path.cwd(), Probe()).vector("abc") == [3.0]


@pytest.mark.parametrize(
    "args",
    [
        {"url": "http://169.254.169.254/latest/"},
        {"url": "http://user@127.0.0.1:8000"},
        {"nested": [{"host": "[::1]"}]},
        {"host": "::ffff:127.0.0.1"},
        {"url": "http://localhost."},
        {"url": "http://10.5.0.2"},
        {"host": "192.168.2.7"},
        {"host": "172.16.0.1"},
        {"url": "file:///etc/hosts"},
        {"input": "http://[::1"},
        {"path": "../secret"},
        {"path": r"folder\..\config"},
        {"path": "%252e%252e%252fdata"},
        {"cmd": "rm -rf /"},
        {"argv": ["rm", "-rf", "data"]},
        {"command": "Remove-Item -Recurse data"},
        {"statement": "DROP TABLE accounts"},
        {"params": '{"host":"127.0.0.1"}'},
    ],
)
def test_tool_policy_rejects_unsafe_actions(args: dict[str, JsonValue]) -> None:
    for payload in (args, json.dumps(args)):
        with pytest.raises(GatewayError) as exc:
            inspect_message({"tool_calls": [{"function": {"name": "run", "arguments": payload}}]})
        assert exc.value.status == 403 and exc.value.code == "unsafe_tool_call"


@pytest.mark.parametrize("value", ['{"url":"bad","url":"ok"}', '{"x":NaN}', "[]", "{", " " * 65537])
def test_invalid_legacy_arguments_are_not_forwarded(value: str) -> None:
    with pytest.raises(GatewayError):
        inspect_message({"function_call": {"arguments": value}})


def test_public_arguments_remain_valid_json_after_redaction() -> None:
    fn: dict[str, JsonValue] = {
        "name": "fetch",
        "arguments": json.dumps(
            {
                "url": "https://example.org/guide",
                "path": "reports/final..txt",
                "query": "How do I format a date?",
                "limit": "42",
                "nested": [{"api_key": "private"}],
                "card": 4111111111111111,
            }
        ),
    }
    inspect_message({"function_call": fn})
    args = json.loads(str(fn["arguments"]))
    assert args["query"] == "How do I format a date?" and args["limit"] == "42"
    assert args["nested"] == [{"api_key": "[REDACTED_KEY]"}]
    assert args["card"] == "[REDACTED_NUMBER]"


def test_parallel_fragments_do_not_share_arguments() -> None:
    frames: list[tuple[dict[str, JsonValue], int]] = []
    parts: list[dict[str, JsonValue]] = []
    for i, arg in [(1, '{"limit":'), (0, '{"url":"https://'), (1, "42}"), (0, 'example.org"}')]:
        fn: dict[str, JsonValue] = {"arguments": arg}
        parts.append(fn)
        frames.append(
            (
                {
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": [{"index": i, "function": fn}]}}
                    ]
                },
                1,
            )
        )
    inspect_frames(frames, Privacy(False))
    assert json.loads(str(parts[0]["arguments"])) == {"limit": 42}
    assert json.loads(str(parts[1]["arguments"])) == {"url": "https://example.org"}
    assert parts[2]["arguments"] == parts[3]["arguments"] == ""
