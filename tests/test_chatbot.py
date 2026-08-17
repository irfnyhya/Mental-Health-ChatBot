"""Regression tests for preprocessing, spelling protection and context scoping.

Run directly (no pytest needed):   python tests/test_chatbot.py
Or with pytest:                    pytest tests/test_chatbot.py

Importing the chatbot module loads the Keras model, so these take a few seconds.
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ChatbotWebsite.chatbot.chatbot import (  # noqa: E402
    NEGATORS,
    context,
    correct_spelling,
    get_response,
    preprocess,
)


def test_negation_is_tagged():
    tokens = preprocess("i don't really feel excited about anything anymore")
    assert "NEG_excited" in tokens, tokens
    assert "excited" not in tokens, tokens


def test_affirmative_is_not_tagged():
    tokens = preprocess("i feel excited")
    assert "excited" in tokens and "NEG_excited" not in tokens, tokens


def test_negation_scope_stops_at_contrastive_conjunction():
    tokens = preprocess("i am not happy but i am coping")
    assert "NEG_happy" in tokens, tokens
    assert "coping" in tokens, tokens
    assert "NEG_coping" not in tokens, tokens


def test_contractions_without_apostrophes_still_negate():
    for text in ["i dont feel happy", "i cant sleep", "i havent felt loved"]:
        tokens = preprocess(correct_spelling(text))
        assert any(t.startswith("NEG_") for t in tokens), (text, tokens)


def test_clinical_terms_survive_spelling_correction():
    # The bare Speller turns these into "motivated", "num", "homelessness",
    # "overlinking" — several of which reverse the user's meaning.
    for term in [
        "demotivated", "unmotivated", "numb", "numbness", "hopelessness",
        "overthinking", "panicky", "burnout", "anhedonia", "rumination",
    ]:
        assert correct_spelling(term) == term, term


def test_correction_never_invents_a_negator():
    # "ever" -> "never" and "cant" -> "can" both flip the sentence's meaning.
    for text in ["i wont ever feel better", "i cant sleep at night", "nothing ever changes"]:
        corrected = correct_spelling(text)
        for word in corrected.split():
            assert word.lower() not in NEGATORS or word in text, (text, corrected)


def test_real_typos_are_still_corrected():
    assert correct_spelling("i feel realy sad todya") == "i feel really sad today"
    assert correct_spelling("im anxous about wrok") == "im anxious about work"
    assert correct_spelling("i cant slep") == "i cant sleep"


def test_context_is_isolated_per_conversation():
    context.clear()
    get_response("Tell me a joke", "user-1")
    get_response("Tell me some quotes", "user-2")
    assert context.get("user-1") == "jokes", dict(context)
    assert context.get("user-2") == "quotes", dict(context)

    # "Another" is the Reiterate intent: it must follow the caller's own context.
    assert "joke" in get_response("Another", "user-1").lower()


def test_context_does_not_grow_without_bound():
    context.clear()
    for n in range(1200):
        get_response("Tell me a joke", f"guest-{n}")
    assert len(context) <= 1000, len(context)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"OK - {len(tests)} tests passed")
