"""Streaming (SSE) behaviour through the full FastAPI stack."""
import json

from tests.conftest import chat


def parse_sse(text: str) -> tuple[list[dict], bool]:
    """Return the JSON events and whether the stream ended with [DONE]."""
    events, done = [], False
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: "), block
        data = block[len("data: "):]
        if data == "[DONE]":
            done = True
        else:
            events.append(json.loads(data))
    return events, done


def content_of(events: list[dict]) -> str:
    return "".join(c["delta"].get("content", "") for e in events for c in e.get("choices", []))


def stream(client, headers, content="hello", **extra):
    r = chat(client, headers, content=content, stream=True, **extra)
    return r


def test_stream_openai_chunk_format(client, admin_headers):
    r = stream(client, admin_headers, content="ping")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events, done = parse_sse(r.text)
    assert done
    assert events[0]["object"] == "chat.completion.chunk"
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert content_of(events) == "ollama says: ping"
    assert len([e for e in events if e["choices"] and e["choices"][0]["delta"].get("content")]) > 1
    finish = [e for e in events if e["choices"] and e["choices"][0]["finish_reason"]]
    assert finish[-1]["choices"][0]["finish_reason"] == "stop"
    last = events[-1]
    assert last["choices"] == [] and last["usage"]["completion_tokens"] == 3 and last["usage"]["available"]
    meta = last["llmops"]
    assert meta["streamed"] is True and meta["ttft_ms"] is not None and meta["provider"] == "fake-ollama"
    assert r.headers["X-Request-ID"] == meta["request_id"] == last["id"]


def test_stream_is_recorded_with_ttft(client, admin_headers):
    events, _ = parse_sse(stream(client, admin_headers, model="echo").text)
    rid = events[-1]["llmops"]["request_id"]
    rec = client.get(f"/v1/requests/{rid}", headers=admin_headers).json()
    assert rec["status"] == "success" and rec["streamed"] is True
    assert rec["ttft_ms"] is not None and rec["ttft_ms"] <= rec["latency_ms"]
    stats = client.get("/admin/stats", headers=admin_headers).json()
    assert stats["streamed_requests"] == 1
    echo = next(m for m in stats["models"] if m["model_id"] == "echo")
    assert echo["ttft_p50_ms"] is not None
    assert "llmops_time_to_first_token_seconds" in client.get("/metrics").text


def test_mock_streams_word_by_word(client, admin_headers):
    events, done = parse_sse(stream(client, admin_headers, content="a b c", model="echo").text)
    assert done and content_of(events) == "echo: a b c"


def test_stream_and_non_stream_share_cache(client, admin_headers):
    first = chat(client, admin_headers, content="shared", temperature=0).json()
    assert first["llmops"]["cache_hit"] is False
    events, done = parse_sse(stream(client, admin_headers, content="shared", temperature=0).text)
    assert done and events[-1]["llmops"]["cache_hit"] is True
    assert content_of(events) == first["choices"][0]["message"]["content"]


def test_streamed_answer_is_cached(client, admin_headers):
    stream(client, admin_headers, content="cache-stream", temperature=0)
    again = chat(client, admin_headers, content="cache-stream", temperature=0).json()
    assert again["llmops"]["cache_hit"] is True
    assert again["choices"][0]["message"]["content"] == "ollama says: cache-stream"


def test_stream_fallback_before_first_token(client, admin_headers):
    r = stream(client, admin_headers, model="resilient")
    assert r.status_code == 200
    events, done = parse_sse(r.text)
    meta = events[-1]["llmops"]
    assert done and meta["fallback_used"] is True and meta["model_id"] == "resilient-backup"
    assert meta["attempts"] == 3


def test_stream_total_failure_is_plain_http_error(client, admin_headers):
    r = stream(client, admin_headers, model="resilient", allow_fallback=False)
    assert r.status_code == 503
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["code"] == "provider_unavailable"


def test_stream_validation_errors_are_plain_http_errors(client, admin_headers):
    assert stream(client, admin_headers, model="nope").status_code == 404
    assert stream(client, admin_headers, model="tiny-context", content="word " * 200).status_code == 400


def test_stream_first_token_timeout_504(client, admin_headers):
    r = stream(client, admin_headers, model="slow")
    assert r.status_code == 504 and r.json()["error"]["code"] == "provider_timeout"


def test_mid_stream_failure_ends_with_error_event(client, admin_headers):
    r = stream(client, admin_headers, model="mid-fail", content="one two three")
    assert r.status_code == 200  # headers were already sent when the failure happened
    events, done = parse_sse(r.text)
    assert done
    assert content_of(events) == "echo:"  # the one word that got through
    err = events[-1]["error"]
    assert err["code"] == "provider_stream_interrupted"
    rec = client.get(f"/v1/requests/{err['request_id']}", headers=admin_headers).json()
    assert rec["status"] == "error" and rec["error_code"] == "provider_stream_interrupted"
    assert rec["streamed"] is True and rec["ttft_ms"] is not None


def test_malformed_line_mid_stream(client, admin_headers):
    events, done = parse_sse(stream(client, admin_headers, content="STREAM_BREAK").text)
    assert done and events[-1]["error"]["code"] == "provider_stream_interrupted"


def test_openai_client_stream_options_accepted(client, admin_headers):
    r = stream(client, admin_headers, model="echo", stream_options={"include_usage": True})
    assert r.status_code == 200 and parse_sse(r.text)[1]


def test_concurrency_slot_released_after_streams(client, admin_headers):
    # fake-ollama allows 2 concurrent; leaking slots would make later streams time out.
    for i in range(5):
        assert parse_sse(stream(client, admin_headers, content=f"n{i}").text)[1]
    sem = client.app.state.container.registry.semaphore("fake-ollama")
    assert sem._value == 2
    assert client.get("/metrics").text.count("llmops_in_flight_requests 0.0") == 1
