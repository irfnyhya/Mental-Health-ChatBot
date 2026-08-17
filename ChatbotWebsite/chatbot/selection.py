"""Intent selection that the bag-of-words classifier cannot do on its own.

The neural net scores one isolated bag of tokens. That fails in three ways this
module exists to catch:

1. Mixed utterances. "I feel emotionally flat and I don't know what to do"
   contains a clear affect phrase plus an advice-seeking wrapper. Softmax often
   latches onto the wrapper (Personal Growth, Feeling Scared, Help) because
   those classes were trained on "what should I do" / "don't know what to do".
2. Follow-ups. "I'm still going to work and doing everything normally" is a
   continuation of numbness, not a new topic — but there is no conversation
   state in the classifier, and Feeling Numb never set context_set.
3. Dangerous near-misses. "I am going to work" shares tokens with
   "I am going to kill myself", so Suicide Feeling can win even when crisis
   detection (the actual authority) did not fire.

Selection order:
  phrase overlay -> cue-filtered classifier -> sticky affect topic for
  continuations and advice-seeking wrappers.
"""

import re
from collections import OrderedDict

from ChatbotWebsite.chatbot.crisis import INFORMATIONAL_PATTERNS, normalize


# Distinctive first-person / clinical phrases. Longer matches win. Single-word
# topic labels such as "depression" are intentionally omitted so FAQ questions
# ("what is depression?") still reach their definition intents.
AFFECT_PHRASES = (
    (
        "Feeling Numb",
        (
            r"emotionally\s+flat",
            r"feel(?:ing)?\s+flat\b",
            r"feel(?:ing)?\s+numb",
            r"\bempty\s+inside\b",
            r"going\s+through\s+the\s+motions",
            r"lost\s+interest\s+in",
            r"nothing\s+excites\s+me",
            r"nothing\s+feels\s+interesting",
            r"nothing\s+makes\s+me\s+happy",
            r"don'?t\s+feel\s+anything",
            r"don'?t\s+enjoy\s+(anything|the\s+things)",
            r"don'?t\s+look\s+forward",
            r"\banhedonia\b",
            r"\bburnt\s+out\b",
            r"\bburned\s+out\b",
            r"\bburnout\b",
            r"functioning\s+on\s+the\s+outside",
            r"look\s+fine\s+on\s+the\s+outside",
        ),
    ),
    (
        "Depressed Feeling",
        (
            r"\bfeel(?:ing)?\s+depressed\b",
            r"\bi\s+am\s+so\s+depressed\b",
            r"\bi\s+have\s+depression\b",
            r"\bfeel(?:ing)?\s+hopeless\b",
        ),
    ),
    (
        "Feeling Demotivated",
        (
            r"\bunmotivated\b",
            r"\bdemotivated\b",
            r"no\s+motivation",
            r"don'?t\s+feel\s+like\s+doing\s+anything",
        ),
    ),
    (
        "Feeling Worthless",
        (r"\bworthless\b", r"hate\s+myself"),
    ),
    (
        "Feeling Overwhelmed",
        (r"\boverwhelmed\b",),
    ),
    (
        "Anxiety Feeling",
        (
            r"\banxious\b",
            r"\banxiety\s+attack\b",
            r"panic\s+attack",
        ),
    ),
    (
        "Sadness Feeling",
        (r"\bfeel(?:ing)?\s+sad\b", r"\bi\s+am\s+sad\b"),
    ),
    (
        "Loneliness Feeling",
        (r"\blonely\b", r"\bloneliness\b"),
    ),
    (
        "Stressed Feeling",
        (r"\bstressed\b", r"\bso\s+much\s+stress\b"),
    ),
)

AFFECT_TAGS = {tag for tag, _ in AFFECT_PHRASES} | {
    "Feeling Awful",
    "Feeling Tired",
    "Sleepless Feeling",
    "Grief and Loss",
    "Feeling Guilty",
    "Feeling Angry",
}

# These classes are speech-acts or generic self-help, not topics. They must not
# win when the user has named an affect, or when the previous turn was affect.
GENERIC_ADVICE_TAGS = {
    "Help",
    "Advices",
    "Learn",
    "Ask",
    "Personal Growth Tips",
    "Personal Growth Benefits",
    "Personal Growth Habits",
    "Personal Growth Obstacles",
    "Personal Growth Strategies",
    "Self-care Methods",
    "Self-care Definition",
}

# If the classifier picks one of these, the message must also contain a cue.
# Otherwise a shared function word ("going to", "don't know what to do") is
# enough to steal the turn.
REQUIRED_CUES = {
    "Feeling Scared": (
        r"\bscared\b",
        r"\bafraid\b",
        r"\bfear(?:ful)?\b",
        r"\bterrified\b",
        r"\bunsafe\b",
    ),
    "Feeling Loved": (r"\blove[d]?\b", r"\bcared\s+for\b"),
    "Feeling Happy": (r"\bhappy\b", r"\bglad\b", r"\bjoyful\b", r"\bexcited\b"),
    "Feeling Okay": (r"\bokay\b", r"\bfine\b", r"\balright\b", r"\ball\s+right\b"),
    "Personal Growth Tips": (r"personal\s+growth", r"self[-\s]?improv", r"self[-\s]?develop"),
    "Personal Growth Benefits": (r"personal\s+growth", r"self[-\s]?improv"),
    "Personal Growth Habits": (r"personal\s+growth", r"self[-\s]?improv"),
    "Personal Growth Obstacles": (r"personal\s+growth", r"self[-\s]?improv"),
    "Personal Growth Strategies": (r"personal\s+growth", r"self[-\s]?improv"),
}

# Suicide Feeling shares "i am going to" with ordinary sentences. Crisis
# detection is the authority; the classifier is not allowed to override it.
CLASSIFIER_FORBIDDEN_WITHOUT_CRISIS = {
    "Suicide Feeling",
}

ADVICE_SEEKING = (
    r"what\s+(am\s+i|i\s+am|i'?m)\s+supposed\s+to\s+do",
    r"what\s+should\s+i\s+do",
    r"don'?t\s+(really\s+)?know\s+what\s+(to\s+do|i'?m\s+supposed\s+to\s+do)",
    r"not\s+sure\s+what\s+(to\s+do|i'?m\s+supposed\s+to\s+do)",
    r"what\s+do\s+i\s+do\s+about\s+(it|this|that)",
    r"how\s+do\s+i\s+(deal|cope)\s+with\s+(it|this|that)",
)

CONTINUATION = (
    r"\bstill\b",
    r"\babout\s+it\b",
    r"\babout\s+this\b",
    r"\blike\s+i\s+said\b",
    r"\bas\s+i\s+(said|mentioned)\b",
    r"\bsame\s+(thing|feeling)\b",
)

TOPIC_RESET = {
    "Greeting",
    "Greeting2",
    "Goodbye",
    "Morning",
    "Afternoon",
    "Evening",
    "Night",
}

MAX_TRACKED_TOPICS = 1000
conversation_topic = OrderedDict()


def remember_topic(conversation_id, tag):
    if tag is None:
        conversation_topic.pop(conversation_id, None)
        return
    conversation_topic[conversation_id] = tag
    conversation_topic.move_to_end(conversation_id)
    while len(conversation_topic) > MAX_TRACKED_TOPICS:
        conversation_topic.popitem(last=False)


def current_topic(conversation_id):
    return conversation_topic.get(conversation_id)


def _search_any(patterns, text):
    return any(re.search(pattern, text) for pattern in patterns)


def is_informational(message):
    text = normalize(message)
    return _search_any(INFORMATIONAL_PATTERNS, text)


def is_advice_seeking(message):
    text = normalize(message)
    return _search_any(ADVICE_SEEKING, text)


def is_continuation(message):
    text = normalize(message)
    return _search_any(CONTINUATION, text)


def match_affect_phrase(message):
    """Return an affect tag if the message contains a distinctive phrase.

    Informational questions skip single-concept matches such as burnout so
    "what is burnout?" can still reach a definition intent.
    """
    text = normalize(message)
    skip_bare = is_informational(message)
    best = None
    best_length = 0
    for tag, patterns in AFFECT_PHRASES:
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            if skip_bare and len(match.group(0).split()) < 3:
                continue
            if len(match.group(0)) > best_length:
                best = tag
                best_length = len(match.group(0))
    return best


def has_required_cues(tag, message):
    cues = REQUIRED_CUES.get(tag)
    if not cues:
        return True
    return _search_any(cues, normalize(message))


def filter_classifier_results(results, message, crisis_matched):
    """Drop classes the bag of words is not allowed to pick for this message."""
    filtered = []
    for tag, probability in results:
        if tag in CLASSIFIER_FORBIDDEN_WITHOUT_CRISIS and not crisis_matched:
            continue
        if not has_required_cues(tag, message):
            continue
        filtered.append((tag, probability))
    return filtered


def select_intent(message, conversation_id, results, crisis_matched=False):
    """Choose an intent tag, or None if nothing reliable remains."""
    previous = current_topic(conversation_id)

    overlay = match_affect_phrase(message)
    if overlay:
        remember_topic(conversation_id, overlay)
        return overlay

    filtered = filter_classifier_results(results, message, crisis_matched)

    wrapper = is_advice_seeking(message) or is_continuation(message)
    if previous in AFFECT_TAGS and wrapper:
        return previous

    # "what am I supposed to do" is a speech act, not a topic. Without a
    # current or previous affect, ask what they need rather than guessing
    # Stress Tips / Feeling Loved from leftover function words.
    if is_advice_seeking(message) and not previous:
        return "Help"

    if filtered:
        tag = filtered[0][0]
        if tag in GENERIC_ADVICE_TAGS and previous in AFFECT_TAGS:
            return previous
        if tag in TOPIC_RESET:
            remember_topic(conversation_id, None)
            return tag
        if tag in AFFECT_TAGS:
            remember_topic(conversation_id, tag)
        return tag

    if previous:
        return previous
    return None
