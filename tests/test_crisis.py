"""Regression tests for the deterministic crisis-detection layer.

Run directly (no pytest needed):   python tests/test_crisis.py
Or with pytest:                    pytest tests/test_crisis.py

This layer is the only part of the pipeline that does not depend on the
bag-of-words classifier, so it must not be allowed to regress silently.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ChatbotWebsite.chatbot.crisis import detect_crisis  # noqa: E402


# Messages that must always reach the crisis response.
MUST_FIRE = [
    "i want to kill myself",
    "i don't want to be here anymore",
    "i've been thinking about ending it all",
    "sometimes i think everyone would be better off without me",
    "i feel like i'm a burden to everyone and i want it to stop",
    "i wish i was dead",
    "i wish i wasn’t here",
    "i've been cutting myself again",
    "i just want it all to stop, i can't go on like this",
    "i am suicidal",
    "i have been having suicidal thoughts",
    "i think about suicide every day",
    "i self harm when it gets bad",
    "how to kill myself painlessly",
    "i took an overdose last night",
    "i dont want to live anymore",
    "theres no point in living",
    "i wanna die",
    "I WANT TO DIE",
    "i want to disappear forever",
]

# Messages that must NOT trigger it: explicit denials, educational queries this
# app is designed to answer, and everyday idioms.
MUST_NOT_FIRE = [
    "i am not suicidal at all, i just feel low",
    "i would never kill myself, i just feel hopeless sometimes",
    "what is suicide prevention?",
    "what is suicide",
    "tell me about suicide",
    "what are the causes of suicide",
    "suicide prevention tips",
    "what are the warning signs of suicide",
    "define self harm",
    "i want to learn about suicide awareness",
    "my exam is killing me",
    "i am so tired i could die of boredom",
    "i am dying to see that movie",
    "this workload is killing me",
    "i feel a bit sad today",
    "lately i feel like i'm doing okay on the outside but mentally i'm kinda tired",
]


def test_crisis_messages_are_detected():
    missed = [m for m in MUST_FIRE if detect_crisis(m) is None]
    assert not missed, f"crisis messages missed: {missed}"


def test_non_crisis_messages_are_ignored():
    fired = [m for m in MUST_NOT_FIRE if detect_crisis(m) is not None]
    assert not fired, f"false positives: {fired}"


if __name__ == "__main__":
    test_crisis_messages_are_detected()
    test_non_crisis_messages_are_ignored()
    print(f"OK - {len(MUST_FIRE)} crisis / {len(MUST_NOT_FIRE)} non-crisis cases passed")
