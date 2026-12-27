"""The reader without a model: what it sends, what it accepts, and what it does with bad answers."""

import json

import anthropic
import httpx2
import pytest

from axiom import reader

CODE = {"pipeline.py": "from prep import scale\nk = 5\nk = 5\n",
        "prep.py": "def scale(x): return x\n"}
GOOD = {"file": "prep.py", "old": "return x", "new": "return x / 2", "why": "w", "confidence": 90}


def answer(mistakes=(), open_choices=()):
    return json.dumps({"p01": {"mistakes": list(mistakes), "open_choices": list(open_choices)}})


@pytest.fixture
def folder(tmp_path):
    for name, text in CODE.items():
        (tmp_path / name).write_text(text)
    return tmp_path


def scripted(*answers):
    """A model that gives these answers in turn, and the prompts it was asked."""
    left, prompts = list(answers), []

    def ask(system, prompt, model):
        prompts.append(prompt)
        return left.pop(0), "some-model"
    return ask, prompts


def test_the_model_sees_the_whole_paper_and_every_file(folder):
    ask, prompts = scripted(answer([GOOD]))
    got = reader.read(folder, "We halve x.", ask=ask)
    assert all(text in prompts[0] for text in ["We halve x.", *CODE.values()])
    assert got == {"mistakes": [GOOD], "open_choices": [], "reader": "some-model", "dropped": []}


def test_a_quote_that_does_not_fit_gets_one_correction(folder):
    twice = GOOD | {"file": "pipeline.py", "old": "k = 5"}
    ask, prompts = scripted(answer([twice]), answer([GOOD]))
    assert reader.read(folder, "", ask=ask)["mistakes"] == [GOOD]
    assert "occurs 2 times in pipeline.py" in prompts[1] and answer([twice]) in prompts[1]


def test_what_is_still_wrong_is_dropped_and_reported(folder):
    lost = GOOD | {"file": "../secret.py"}
    ask, prompts = scripted(answer([lost, GOOD]), answer([lost, GOOD]))
    got = reader.read(folder, "", ask=ask)
    assert got["mistakes"] == [GOOD] and len(got["dropped"]) == 1 and len(prompts) == 2


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"p01": {"mistakes": []}}', answer(["x"]),
                                  answer([GOOD | {"old": 3}]),
                                  answer([], [{"setting": "s", "file": "f", "old": "o",
                                               "values": [1]}])])
def test_an_answer_in_another_format_is_an_error(text):
    with pytest.raises(reader.ReaderError):
        reader.parse(text)


def test_large_code_is_refused_not_cut():
    with pytest.raises(ValueError, match="characters"):
        reader.question("", {"pipeline.py": "x" * reader.MAX_CHARS})


def fake_api(text, stop="end_turn", status=200):
    """The real SDK against a pretend server. Returns the client and the requests it received."""
    got = []

    def handle(request):
        got.append(json.loads(request.content) | {"beta": request.headers.get("anthropic-beta")})
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {
                "type": "authentication_error", "message": "no"}})
        usage = {"input_tokens": 1, "output_tokens": 1}
        events = [
            {"type": "message_start", "message": {
                "id": "m", "type": "message", "role": "assistant", "model": "model-that-answered",
                "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text",
                                                                          "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta",
                                                                  "text": text}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
             "usage": usage},
            {"type": "message_stop"}]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0), got


def test_the_request_to_the_api():
    client, got = fake_api(answer([GOOD]))
    text, who = reader.ask_api("rules", "question", "claude-opus-5-6", client)
    assert reader.parse(text)["mistakes"] == [GOOD] and who == "model-that-answered"
    sent = got[0]
    assert sent["model"] == "claude-opus-5-6" and sent["system"] == "rules" and sent["stream"]
    assert sent["output_config"]["format"]["schema"] == reader.SCHEMA
    assert sent["fallbacks"] == "default" and reader.FALLBACK_BETA in sent["beta"]
    assert "tools" not in sent


def test_a_model_without_fallbacks_is_not_sent_the_field():
    client, got = fake_api(answer())
    reader.ask_api("", "q", "claude-haiku-5-5", client)
    assert "fallbacks" not in got[0]


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_unfinished_answer_is_never_used(stop):
    client, _ = fake_api(answer([GOOD]), stop)
    with pytest.raises(reader.ReaderError, match=stop):
        reader.ask_api("", "q", "claude-opus-5-6", client)


def test_a_missing_sign_in_is_explained():
    client, _ = fake_api("", status=401)
    with pytest.raises(reader.ReaderError, match="not signed in"):
        reader.ask_api("", "q", "claude-opus-5-6", client)
