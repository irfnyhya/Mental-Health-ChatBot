import re

# Deterministic crisis detection.
#
# This runs BEFORE the intent classifier and bypasses it entirely on a match.
# The classifier is a bag-of-words model: it cannot represent negation and it
# spreads a softmax over 186 classes, so risk phrases such as "everyone would be
# better off without me" can land on an unrelated (even positive) intent. Risk
# detection must not depend on it.
#
# Tuned for recall. A false positive shows someone a helpline they did not need;
# a false negative misses someone who did.


# Contractions are expanded before matching so patterns only need one spelling.
CONTRACTIONS = [
    (r"\bcan\s*'?\s*t\b", "can not"),
    (r"\bwon\s*'?\s*t\b", "will not"),
    (r"\bdon\s*'?\s*t\b", "do not"),
    (r"\bdoesn\s*'?\s*t\b", "does not"),
    (r"\bdidn\s*'?\s*t\b", "did not"),
    (r"\bain\s*'?\s*t\b", "am not"),
    (r"\bisn\s*'?\s*t\b", "is not"),
    (r"\baren\s*'?\s*t\b", "are not"),
    (r"\bwasn\s*'?\s*t\b", "was not"),
    (r"\bweren\s*'?\s*t\b", "were not"),
    (r"\bwouldn\s*'?\s*t\b", "would not"),
    (r"\bshouldn\s*'?\s*t\b", "should not"),
    (r"\bcouldn\s*'?\s*t\b", "could not"),
    (r"\bhaven\s*'?\s*t\b", "have not"),
    (r"\bhasn\s*'?\s*t\b", "has not"),
    (r"\bhadn\s*'?\s*t\b", "had not"),
    (r"\bi\s*'?\s*m\b", "i am"),
    (r"\bi\s*'?\s*ve\b", "i have"),
    (r"\bi\s*'?\s*ll\b", "i will"),
    (r"\bi\s*'?\s*d\b", "i would"),
    (r"\bwanna\b", "want to"),
    (r"\bgonna\b", "going to"),
    (r"\bcannot\b", "can not"),
]

# Risk phrases, grouped by category so the log/response can be tuned later.
# \W* between words keeps "self harm" / "self-harm" / "selfharm" on one pattern.
RISK_PATTERNS = {
    "active_ideation": [
        r"\bkill(ing)?\s+my\s*self\b",
        r"\bend(ing)?\s+(my\s+life|it\s+all|things)\b",
        r"\btak(e|ing)\s+my\s+own\s+life\b",
        r"\bcommit(ting)?\s+suicide\b",
        r"\bwant\s+to\s+die\b",
        r"\bbetter\s+off\s+dead\b",
        r"\bdo\s+not\s+want\s+to\s+(live|be\s+alive)\b",
        r"\bno\s+(reason|point)\s+(to\s+live|in\s+living|living)\b",
    ],
    "passive_ideation": [
        r"\bbetter\s+off\s+without\s+me\b",
        r"\bwish\s+i\s+(was|were)\s+(dead|gone|never\s+born)\b",
        r"\bwish\s+i\s+(was|were)\s*n[o']?t\s+here\b",
        r"\bdo\s+not\s+want\s+to\s+be\s+here\s+anymore\b",
        r"\bwant\s+to\s+disappear\b",
        r"\b(never|not)\s+wake\s+up\b",
        r"\b(stop|cease)\s+existing\b",
        r"\bcease\s+to\s+exist\b",
        r"\bcan\s+not\s+(go\s+on|take\s+(this|it)\s+anymore|do\s+this\s+anymore)\b",
        r"\bgive\s+up\s+on\s+life\b",
        r"\bwant\s+(it|everything|the\s+pain)\s+to\s+stop\b",
        r"\bburden\s+(to|on)\s+(everyone|everybody|my\s+family|people)\b",
    ],
    "self_harm": [
        r"\b(i|i've|i have|been|keep)\s+(\w+\s+)?self\W*harm(ing|ed)?\b",
        r"\b(hurt|harm|cut|cutting|burn|burning)\s+my\s*self\b",
        r"\boverdos(e|ing)\b",
        r"\bod\s+on\b",
    ],
    "means_or_plan": [
        r"\bhow\s+to\s+(kill|end)\b",
        r"\bways?\s+to\s+die\b",
        r"\bpainless\s+way\b",
        r"\bsuicide\s+note\b",
        r"\b(wrote|writing|written)\s+a\s+(note|letter)\s+.*\b(goodbye|last)\b",
        r"\bsaying\s+goodbye\s+to\s+everyone\b",
    ],
}

# Bare topic words. On their own these are ambiguous: "I am suicidal" is a
# disclosure, "what is suicide prevention?" is a question this app is built to
# answer. They fire UNLESS the message reads as an informational query. Every
# pattern in RISK_PATTERNS above fires regardless of framing.
TOPIC_TERMS = [
    (r"\bsuicidal\b", "active_ideation"),
    (r"\bsuicide\b", "active_ideation"),
    (r"\bself\W*harm(ing|ed)?\b", "self_harm"),
]

INFORMATIONAL_PATTERNS = [
    r"\bwhat\s+(is|are|does|do)\b",
    r"\bwho\s+(is|are)\b",
    r"\bwhy\s+(do|does|is|are)\b",
    r"\bdefine\b",
    r"\bdefinition\b",
    r"\b(tell|teach)\s+me\s+(about|more)\b",
    r"\bexplain\b",
    r"\bi\s+want\s+to\s+(learn|know|read)\s+about\b",
    r"\b(causes?|effects?|signs?|symptoms?|statistics?|facts?|types?|risks?)\s+of\b",
    r"\b(prevention|awareness)\b",
    r"\bhow\s+(can|do)\s+(i|we|you)\s+help\b",
    r"\bwarning\s+signs?\b",
]

# Explicit self-denials. Narrow on purpose: only clear statements that the user
# is NOT at risk suppress the override. Anything ambiguous still fires.
DENIAL_PATTERNS = [
    r"\b(i\s+am|i\s+was)\s+not\s+suicidal\b",
    r"\bnot\s+suicidal\s+(at\s+all|though|but)\b",
    r"\bi\s+(would|will)\s+never\s+(kill|hurt|harm)\s+my\s*self\b",
    r"\bi\s+do\s+not\s+want\s+to\s+(kill|hurt|harm)\s+my\s*self\b",
    r"\bi\s+am\s+not\s+(thinking|planning)\s+(about|of)\s+(suicide|killing)\b",
    r"\bno\s+(plans?|intention)\s+to\s+(kill|hurt|harm|die|end)\b",
    r"\bi\s+do\s+not\s+have\s+suicidal\s+thoughts\b",
]

# Kept to plain ASCII: this string is written to the messages table, and a
# non-utf8mb4 MySQL column would otherwise mangle the most important reply the
# chatbot can send.
CRISIS_RESPONSE = (
    "I want to stop and take what you just said seriously. It sounds like you may be "
    "in a lot of pain right now, and you deserve support from someone who can be fully "
    "present with you - which is more than I can offer as a chatbot.\n\n"
    "Please reach out to someone now:\n"
    "- Befrienders Kuala Lumpur: 03-7627 2929 (24 hours)\n"
    "- MIASA Crisis Helpline: 1-800-82-0066\n"
    "- Outside Malaysia: please contact your local crisis line or emergency services.\n"
    "- More numbers are on the SOS page of this site.\n\n"
    "If you are in immediate danger, please call your local emergency number or go to "
    "the nearest emergency department.\n\n"
    "If you feel able to, is there someone you trust - a friend, a family member, or a "
    "doctor - who could be with you right now? I am still here to listen."
)


def normalize(message):
    """Lowercase, unify quote characters, expand contractions, collapse spacing."""
    text = message.lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9'\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_crisis(message):
    """Return the matched risk category, or None.

    A category is returned even when the phrase refers to somebody else ("my
    friend wants to die") — that person also needs the helpline information.
    """
    text = normalize(message)

    for pattern in DENIAL_PATTERNS:
        if re.search(pattern, text):
            return None

    # Risk statements fire regardless of how the message is framed.
    for category, patterns in RISK_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return category

    # Bare topic words only fire when the message is not an informational query.
    is_informational = any(
        re.search(pattern, text) for pattern in INFORMATIONAL_PATTERNS
    )
    if not is_informational:
        for pattern, category in TOPIC_TERMS:
            if re.search(pattern, text):
                return category
    return None
