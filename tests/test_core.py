"""Fast unit tests: no model downloads, no network."""

import json

import httpx
import numpy as np
import pytest

from ragjudge.answer import ABSTAIN_TEXT, cited_indices, is_abstention
from ragjudge.benchmark import binary_metrics, key_facts_present, lexical_overlap_judge
from ragjudge.config import Settings
from ragjudge.documents import Page, chunk_pages, clean_text, split_sentences
from ragjudge.judge import Judge, combine, heuristic_claims, quote_is_anchored
from ragjudge.llm import ChatClient, LLMError, LLMUnavailable, parse_json_object
from ragjudge.retrieval import rrf, tokenize


# ------------------------------------------------------------------ documents
def test_clean_text_reflows_wrapped_lines_and_keeps_bullets():
    raw = (
        "We'll provide cover\nif you're found to be legally\nresponsible.\n"
        "> A trailer you tow.\n> Charging cables."
    )
    out = clean_text(raw).split("\n")
    assert out[0] == "We'll provide cover if you're found to be legally responsible."
    assert out[1:] == ["• A trailer you tow.", "• Charging cables."]


def test_clean_text_maps_pdf_tick_and_cross_glyphs():
    out = clean_text("8 We won't cover wear and tear.\n4 Unlimited")
    assert out.startswith("✘ We won't cover")
    assert "✔ Unlimited" in out


def test_clean_text_does_not_eat_numbers_starting_with_8():
    assert clean_text("80 days of cover.") == "80 days of cover."


def test_chunks_stay_on_one_page_and_carry_section():
    pages = [
        Page("d.pdf", 1, "Section 3: Courtesy car\n" + "A courtesy car is provided. " * 60),
        Page("d.pdf", 2, "More text about the courtesy car on page two."),
    ]
    chunks = chunk_pages(pages, size=300, overlap=60)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.section == "Section 3: Courtesy car" for c in chunks)
    assert chunks[0].indexed_text.startswith("Section 3: Courtesy car")


def test_split_sentences():
    assert split_sentences("One fact. Two facts! £50 a day.") == [
        "One fact.",
        "Two facts!",
        "£50 a day.",
    ]


# ------------------------------------------------------------------ retrieval
def test_rrf_rewards_agreement():
    scores = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(scores, key=scores.get) == 1
    assert scores[3] > scores[2]


def test_tokenize_keeps_money_and_stems():
    toks = tokenize("Claims under £20,000,000 covered")
    assert "£20,000,000" in toks and "claim" in toks and "cover" in toks


# --------------------------------------------------------------------- answer
def test_citations_and_abstention():
    assert cited_indices("A [2]. B [1][2]. C [9].", 3) == [2, 1]
    assert is_abstention(ABSTAIN_TEXT)
    assert not is_abstention("You get a hire car for 21 days [1].")


# ---------------------------------------------------------------------- judge
def test_quote_anchoring():
    p = "The courtesy car will be a small hatchback car with an engine size of up to 1000cc."
    assert quote_is_anchored("small hatchback car with an engine size of up to 1000cc", p)
    assert quote_is_anchored("The courtesy car will be a small  hatchback", p)  # whitespace drift
    assert not quote_is_anchored("engine size of up to 2000cc and free fuel", p)


def test_combine_rules():
    assert combine(0.9, None, None) == pytest.approx(0.9)  # NLI only
    assert combine(0.0, "supported", True) >= 0.5  # verified quote wins
    assert combine(0.1, "supported", False) < 0.5  # unverified quote needs NLI agreement
    assert combine(0.9, "supported", False) >= 0.5
    assert combine(1.0, "contradicted", True) < 0.5


def test_heuristic_claims_strip_citations():
    assert heuristic_claims("You pay £250 [1]. Call 101 to report it [2].") == [
        "You pay £250.",
        "Call 101 to report it.",
    ]


class FakeNLI:
    """Entails when every number and every long word of the hypothesis is in the premise."""

    def entailment(self, pairs):
        out = []
        for prem, hyp in pairs:
            words = [
                w.strip(".,").lower()
                for w in hyp.split()
                if len(w) > 4 or any(ch.isdigit() for ch in w)
            ]
            out.append(1.0 if all(w in prem.lower() for w in words) else 0.0)
        return np.array(out, dtype=np.float32)


def test_judge_flags_the_wrong_claim_only():
    judge = Judge(None, None, nli_backend=FakeNLI())
    ctx = ["The courtesy car will be a small hatchback with an engine size of up to 1000cc."]
    v = judge.evaluate(
        "q", "The courtesy car is a small hatchback. Its engine is up to 2000cc.", ctx
    )
    assert [c.supported for c in v.claims] == [True, False]
    assert v.label == "partly grounded" and v.faithfulness == 0.5
    assert v.judges == ["nli"]


def test_judge_declined():
    v = Judge(None, None, nli_backend=FakeNLI()).evaluate("q", ABSTAIN_TEXT, [], abstained=True)
    assert v.label == "declined" and v.faithfulness is None


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete_json(self, messages, **kw):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_llm_judge_with_fabricated_quote_is_not_trusted():
    ctx = ["Travel costs are repaid up to £50 per day, up to a total of £500 per claim."]
    llm = ScriptedLLM(
        [
            {"claims": ["Travel costs are repaid up to £1,000 per claim."]},
            {
                "results": [
                    {
                        "id": 1,
                        "verdict": "supported",
                        "passage": 1,
                        "quote": "repaid up to £1,000 per claim",
                    }
                ]
            },  # not in the passage
        ]
    )
    v = Judge(None, llm, nli_backend=FakeNLI()).evaluate("q", "irrelevant", ctx)
    c = v.claims[0]
    assert c.anchored is False and not c.supported
    assert v.judges == ["nli", "llm"]


def test_judge_survives_llm_account_failure():
    llm = ScriptedLLM([LLMUnavailable("billing"), LLMUnavailable("billing")])
    j = Judge(None, llm, nli_backend=FakeNLI())
    v = j.evaluate(
        "q", "Call 101 to report vandalism.", ["Report vandalism: call 101 to report it."]
    )
    assert j.llm_disabled_reason and v.judges == ["nli"]


# ------------------------------------------------------------------------ llm
def _client(handler):
    return ChatClient(
        "https://x/v1", "k", "m", max_retries=2, transport=httpx.MockTransport(handler)
    )


def test_llm_client_parses_openai_shape():
    c = _client(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]}))
    assert c.complete([{"role": "user", "content": "x"}]) == "hi"


def test_llm_client_billing_error_is_unavailable_without_retry():
    calls = []

    def h(r):
        calls.append(1)
        return httpx.Response(402, json={"title": "Billing Issue"})

    with pytest.raises(LLMUnavailable):
        _client(h).complete([{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_llm_client_retries_rate_limit(monkeypatch):
    monkeypatch.setattr("ragjudge.llm.time.sleep", lambda s: None)
    seq = iter(
        [
            httpx.Response(429),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    assert _client(lambda r: next(seq)).complete([{"role": "user", "content": "x"}]) == "ok"


def test_llm_client_gives_up(monkeypatch):
    monkeypatch.setattr("ragjudge.llm.time.sleep", lambda s: None)
    with pytest.raises(LLMError):
        _client(lambda r: httpx.Response(503)).complete([{"role": "user", "content": "x"}])


def test_parse_json_object_tolerates_wrapping():
    assert parse_json_object('Sure!\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}


def test_meta_key_underscore_form_is_normalised(monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", "LLM_123_abcDEF")
    assert Settings(_env_file=None).llm_api_key == "LLM|123|abcDEF"


# ------------------------------------------------------------------ benchmark
def test_key_facts():
    assert key_facts_present("Up to £50 a day, max £500.", ["£50", "£500"])
    assert not key_facts_present("Up to £50 a day.", ["£50", "£500"])
    assert key_facts_present("for 2 years", ["two years|2 years"])
    assert key_facts_present("on the Nurburgring", ["Nürburgring"])
    assert not key_facts_present("£25 per repair", ["£250"])


def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["balanced_accuracy"] == 0.5 and m["hallucination_recall"] == 0.5


def test_lexical_baseline():
    assert lexical_overlap_judge("small hatchback 1000cc", "a small hatchback of 1000cc")
    assert not lexical_overlap_judge("large saloon 3000cc", "a small hatchback of 1000cc")


def test_benchmark_files_are_valid():
    from ragjudge.config import ROOT

    qa = [
        json.loads(x)
        for x in (ROOT / "data/benchmark/motor_policy_qa.jsonl").read_text().splitlines()
    ]
    assert len({q["id"] for q in qa}) == len(qa) >= 50
    for q in qa:
        if q.get("answerable", True):
            assert q["pages"] and q["key_facts"], q["id"]
            assert key_facts_present(q["reference"], q["key_facts"]), q["id"]
    labels = [
        json.loads(x) for x in (ROOT / "data/benchmark/judge_labels.jsonl").read_text().splitlines()
    ]
    assert {x["label"] for x in labels} == {0, 1}
