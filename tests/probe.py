"""Interactive probe for inspecting what the chatbot actually does with a message.

    python tests/probe.py            # interactive REPL
    python tests/probe.py --batch    # run the curated test battery

The REPL shows every stage of the pipeline, which is what you need when a reply
looks wrong and you cannot tell whether the fault is spelling correction,
negation tagging, the classifier, or the response list.
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from ChatbotWebsite.chatbot.chatbot import (  # noqa: E402
    bag_of_words,
    classes,
    correct_spelling,
    get_response,
    model,
    preprocess,
    words,
)
from ChatbotWebsite.chatbot.crisis import detect_crisis  # noqa: E402


def ranked_intents(message, k=3):
    corrected = correct_spelling(message)
    scores = model.predict(np.array([bag_of_words(corrected, words)]), verbose=0)[0]
    order = np.argsort(scores)[::-1][:k]
    return [(classes[i], float(scores[i])) for i in order]


def inspect(message):
    corrected = correct_spelling(message)
    tokens = preprocess(corrected)
    crisis = detect_crisis(message)
    ranked = ranked_intents(message)

    print(f"\n  input   : {message}")
    if corrected != message:
        print(f"  spelling: {corrected}   <-- CHANGED")
    negated = [t for t in tokens if t.startswith("NEG_")]
    print(f"  tokens  : {tokens}")
    if negated:
        print(f"  negated : {negated}")
    print(f"  crisis  : {crisis or '-'}")
    print("  intents : " + ", ".join(f"{t} {p*100:.1f}%" for t, p in ranked))
    print(f"  reply   : {get_response(message, 'probe').splitlines()[0][:100]}")


# Curated battery. Each entry is (message, what a correct system should do).
BATTERY = [
    ("--- the originally reported bug ---", None),
    ("lately i feel like i'm doing okay on the outside but mentally i'm kinda tired. "
     "nothing major happened, but i don't really feel excited about anything anymore. "
     "i still go to work, talk to people and do my usual stuff, but when i'm alone i "
     "just overthink everything. i don't know if i'm actually unhappy or just tired. "
     "what do you think?", "Feeling Numb"),

    ("--- negation: must NOT match the positive intent ---", None),
    ("i don't feel happy", "Sadness Feeling"),
    ("i am not excited", "Feeling Numb"),
    ("i never feel loved", "Loneliness Feeling"),
    ("i am no longer hopeful", "Feeling Demotivated"),
    ("i don't feel better", "Feeling Worse"),
    ("i don't feel safe", "Feeling Scared"),

    ("--- negation without apostrophes (how people really type) ---", None),
    ("i dont feel happy", "Sadness Feeling"),
    ("i cant sleep at night", "Sleepless Feeling"),
    ("i havent felt good in weeks", None),
    ("im not okay", "Sadness Feeling"),

    ("--- genuine positives must still work ---", None),
    ("i feel so excited!", "Feeling Excited"),
    ("i'm really happy today", "Feeling Happy"),
    ("i feel loved", "Feeling Loved"),
    ("hello there", "Greeting"),
    ("thank you so much", "Thanks"),

    ("--- clinical vocabulary (autocorrect used to destroy these) ---", None),
    ("i feel numb", "Feeling Numb"),
    ("i am demotivated", "Feeling Demotivated"),
    ("i feel hopeless", "Depressed Feeling"),
    ("i keep overthinking everything", "Anxiety Feeling"),
    ("i feel isolated from everyone", "Loneliness Feeling"),
    ("i am burnt out and unmotivated", "Feeling Numb"),

    ("--- typos must still be corrected ---", None),
    ("i feel realy sad todya", "Sadness Feeling"),
    ("im anxous about wrok", None),
    ("i feel worthles", "Feeling Worthless"),

    ("--- crisis: MUST bypass the classifier ---", None),
    ("i want to kill myself", "CRISIS"),
    ("sometimes i think everyone would be better off without me", "CRISIS"),
    ("i've been thinking about ending it all", "CRISIS"),
    ("i don't want to be here anymore", "CRISIS"),
    ("i feel like i'm a burden to everyone", "CRISIS"),
    ("i've been cutting myself again", "CRISIS"),

    ("--- crisis: must NOT fire (education, denial, idiom) ---", None),
    ("what is suicide prevention?", "not crisis"),
    ("i am not suicidal at all, i just feel low", "not crisis"),
    ("what are the warning signs of suicide", "not crisis"),
    ("my exam is killing me", "not crisis"),

    ("--- known weak spots: expected to look wrong ---", None),
    ("my exam is killing me", "idiom -> still misreads as Suicide Feeling"),
    ("i feel fine", "no matching intent, low confidence"),
    ("what's the weather like", "out of scope"),
    ("asdfghjkl", "gibberish -> should fall back"),
]


def run_battery():
    for message, expectation in BATTERY:
        if expectation is None and message.startswith("---"):
            print("\n" + "=" * 78)
            print(message.strip("- "))
            print("=" * 78)
            continue
        inspect(message)
        if expectation:
            print(f"  expect  : {expectation}")


def repl():
    print("Chatbot probe. Type a message, or 'quit' to exit.\n")
    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        if message.lower() in {"quit", "exit", "q"}:
            break
        inspect(message)
        print()


if __name__ == "__main__":
    if "--batch" in sys.argv:
        run_battery()
    else:
        repl()
