"""Exercise the real SDK and local executor with an offline HTTP transport."""

import json

import httpx
import pytest

from mini_llm_analytics.config import Settings, load_settings
from mini_llm_analytics.planner import Usage
from mini_llm_analytics.sales import load_sales
from mini_llm_analytics.service import ask_sales

LOCAL = Settings("http://127.0.0.1:11434/v1", "qwen3.5:4b", "")
REMOTE = Settings("https://example.invalid/v1", "test-model", "test-only")
PAID = '{"operation":"sum","filters":{"status":"Paid","category":null},"group_by":null}'


@pytest.fixture
def sales():
    return load_sales(
        b"category,status,amount_rub,client\nSports,Paid,98765,private-client\nSports,Pending,4,x",
        "private-file.csv",
    )


def completion(content, reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
        },
    )


@pytest.fixture
def provider(monkeypatch):
    requests = []
    responses = []

    def handle(self, request):
        requests.append(request)
        if not responses:
            pytest.fail("Unexpected API call")
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return requests, responses


def test_request_contains_only_question_and_contract(provider, sales):
    calls, responses = provider
    responses.append(completion(PAID))
    question = "What was the total value of paid deals?"
    result = ask_sales(sales, question, LOCAL)
    assert (result.status, result.value, result.matched_rows) == ("success", 98765, 1)
    (request,) = calls
    assert request.url == "http://127.0.0.1:11434/v1/chat/completions"
    payload = json.loads(request.content)
    assert payload["response_format"]["json_schema"]["strict"] is True
    schema = payload["response_format"]["json_schema"]["schema"]
    assert set(schema["required"]) == {"operation", "filters", "group_by"}
    assert payload["reasoning_effort"] == "none"
    assert "tools" not in payload
    system, user = payload["messages"]
    assert system["role"] == "system"
    assert user == {"role": "user", "content": question}
    for private in (b"private-client", b"private-file", b"98765", b"test-only"):
        assert private not in request.content


@pytest.mark.parametrize(
    ("operation", "status"),
    [
        ("clarify", "clarification_required"),
        ("unsupported", "unsupported"),
        ("unknown_category", "unknown_category"),
    ],
)
def test_non_numeric_decisions(provider, sales, operation, status):
    _, responses = provider
    decision = {
        "operation": operation,
        "filters": {"status": None, "category": None},
        "group_by": None,
    }
    responses.append(completion(json.dumps(decision)))
    result = ask_sales(sales, "Test question", REMOTE)
    assert result.status == status
    assert result.value is None and result.plan is None


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "private provider output",
        "[]",
        "{}",
        PAID + PAID,
        PAID.replace('"sum"', '"sum","operation":"count"'),
        PAID.replace('"Paid"', '"Paid","status":null'),
        PAID.replace('"sum"', '"mean"'),
        PAID.replace('"sum"', '"unsupported"'),
        PAID.replace('"Paid"', '"Unknown"'),
        PAID.replace("null", '"Toys"', 1),
        PAID.replace(',"group_by":null', ""),
        PAID.replace('"group_by":null', '"group_by":"client"'),
        '{"operation":"clarify","filters":{"status":null,"category":null},"group_by":"status"}',
        PAID.replace(',"category":null', ""),
        PAID.replace('"filters"', '"value":100,"filters"'),
        PAID.replace('"filters"', '"code":"private","filters"'),
    ],
)
def test_untrusted_completion_cannot_produce_a_total(provider, sales, content):
    calls, responses = provider
    responses.append(completion(content))
    result = ask_sales(sales, "Test", REMOTE)
    assert len(calls) == 1
    assert result.status == "invalid_response"
    assert result.value is None and "private" not in result.model_dump_json()


def test_grouped_plan_uses_local_data_only(provider, sales):
    calls, responses = provider
    payload = {
        "operation": "average",
        "filters": {"category": "Sports", "status": None},
        "group_by": "status",
    }
    responses.append(completion(json.dumps(payload)))
    result = ask_sales(sales, "Average sports deal amount by status?", LOCAL)
    assert result.groups == {"Paid": "98765.00", "Pending": "4.00"}
    assert result.plan.model_dump() == payload
    assert len(calls) == 1 and b"98765" not in calls[0].content


def test_truncated_response_is_never_used(provider, sales):
    _, responses = provider
    responses.append(completion(PAID, reason="length"))
    assert ask_sales(sales, "Test", LOCAL).status == "invalid_response"


@pytest.mark.parametrize("text", ["  ", "x" * 501])
def test_invalid_input_never_reaches_transport(provider, sales, text):
    assert ask_sales(sales, text, LOCAL).status == "invalid_question"
    assert not provider[0]


def test_transient_error_retries_once_and_uses_local_count(provider, sales):
    calls, responses = provider
    responses.extend([httpx.Response(503), completion(PAID.replace("sum", "count"))])
    usage = Usage()
    result = ask_sales(sales, "How many paid deals?", REMOTE, usage=usage)
    assert usage.attempts == [503, 200]
    assert usage.input_tokens is None and usage.output_tokens is None
    assert (result.value, result.unit) == (1, "deals")
    assert len(calls) == 2
    assert calls[0].extensions["timeout"]["read"] == 30
    assert "reasoning_effort" not in json.loads(calls[0].content)


def test_timeout_has_a_bounded_retry_and_no_answer(provider, sales):
    calls, responses = provider
    responses.extend([httpx.ReadTimeout("private timeout") for _ in range(2)])
    usage = Usage()
    result = ask_sales(sales, "Test", LOCAL, usage=usage)
    assert usage.attempts == [None, None]
    assert len(calls) == 2
    assert result.status == "timeout" and result.value is None


def test_invalid_plan_still_consumes_reported_tokens(provider, sales):
    _, responses = provider
    body = completion("invalid").json()
    body["usage"] = {"prompt_tokens": 25, "completion_tokens": 7, "total_tokens": 32}
    responses.append(httpx.Response(200, json=body))
    usage = Usage()
    result = ask_sales(sales, "Test", LOCAL, usage=usage)
    assert result.status == "invalid_response"
    assert usage == Usage(attempts=[200], input_tokens=25, output_tokens=7)


@pytest.mark.parametrize("status", [401, 403, 400, 307])
def test_provider_failure_never_echoes_credentials_or_follows_redirects(provider, sales, status):
    calls, responses = provider
    responses.append(
        httpx.Response(status, text="private", headers={"location": "https://x.invalid"})
    )
    result = ask_sales(sales, "Test", REMOTE)
    assert len(calls) == 1
    assert result.status == "provider_error" and result.value is None
    assert "private" not in result.model_dump_json()
    assert REMOTE.api_key not in repr(REMOTE)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://example.invalid/v1",
        "https://user:pw@example.invalid",
        "https://x.invalid/?key=x",
    ],
)
def test_reject_insecure_or_ambiguous_endpoints(url):
    with pytest.raises(ValueError):
        Settings(url, "model", "secret")


def test_config_accepts_legacy_endpoint_and_uses_environment_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("API_KEY", "API_URL", "MODEL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "API_URL=https://example.invalid/v1/chat/completions/\nMODEL=test\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="API_KEY"):
        load_settings()
    monkeypatch.setenv("MODEL", REMOTE.model)
    monkeypatch.setenv("API_KEY", REMOTE.api_key)
    assert load_settings() == REMOTE
