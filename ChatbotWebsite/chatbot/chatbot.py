import json
import random
import hashlib
import os
import re
from collections import Counter, OrderedDict
import numpy as np
import nltk
import pickle
from autocorrect import Speller
from nltk.stem import WordNetLemmatizer

from ChatbotWebsite.chatbot.crisis import detect_crisis, CRISIS_RESPONSE
from ChatbotWebsite.chatbot.selection import current_topic, remember_topic, select_intent

from ChatbotWebsite.chatbot.paths import static_path

if os.environ.get("VERCEL"):
    os.environ.setdefault("NLTK_DATA", "/tmp/nltk_data")

try:
    nltk.download("punkt", quiet=True)
    nltk.download("wordnet", quiet=True)
except Exception:
    pass

# Lemmatizer
lemmatizer = WordNetLemmatizer()

# Speller is expensive to build, so build it once instead of per request
spell = Speller()

# Bump this whenever preprocessing changes, so a stale data.pickle/chatbot-model.h5
# pair is retrained instead of silently producing wrong class indices.
PREPROCESS_VERSION = 3

INTENTS_PATH = static_path("data", "intents.json")
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(_ROOT, "chatbot-model.h5")
PICKLE_PATH = os.path.join(_ROOT, "data.pickle")

# load intents
with open(INTENTS_PATH) as file:
    intents = json.load(file)


def intents_fingerprint():
    """Identify the training data, so edits to intents.json force a retrain."""
    tags = [intent["tag"] for intent in intents["intents"]]
    patterns = [p for intent in intents["intents"] for p in intent["patterns"]]
    blob = json.dumps({"tags": tags, "patterns": patterns}, sort_keys=True)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return f"v{PREPROCESS_VERSION}:{digest}"


# --- Negation-aware preprocessing -------------------------------------------
#
# A bag of words has no word order, so "I feel excited" and "I do not feel
# excited" produce the identical vector. Tokens falling inside the scope of a
# negator are prefixed with "NEG_" so that NEG_excited is a separate feature
# from excited, which gives the model something to learn from.
#
# Scope runs from the negator up to NEGATION_WINDOW tokens, ending early at
# punctuation or a contrastive conjunction ("I am not happy but I am coping").

NEGATORS = {
    "not", "n't", "never", "no", "none", "nothing", "nobody", "neither", "nor",
    "hardly", "barely", "scarcely", "without", "cannot", "lack", "lacking",
}

# People routinely type contractions without the apostrophe. NLTK tokenizes
# "don't" into ["do", "n't"] but leaves "dont" as a single unknown token, so the
# negator would be invisible to the tagger below. Normalise before tokenizing.
CONTRACTION_NORMALIZATIONS = {
    "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "cant": "can't",
    "wont": "won't", "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't",
    "werent": "weren't", "couldnt": "couldn't", "shouldnt": "shouldn't",
    "wouldnt": "wouldn't", "havent": "haven't", "hasnt": "hasn't",
    "hadnt": "hadn't", "aint": "ain't", "neednt": "needn't",
    "im": "i'm", "ive": "i've", "youre": "you're", "theyre": "they're",
    "thats": "that's", "whats": "what's",
}

CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(CONTRACTION_NORMALIZATIONS) + r")\b", re.IGNORECASE
)


def expand_contractions(text):
    return CONTRACTION_RE.sub(
        lambda m: CONTRACTION_NORMALIZATIONS[m.group(0).lower()], text
    )

SCOPE_TERMINATORS = {"but", "although", "though", "however", "except", "yet"}

PUNCTUATION = {".", ",", ";", ":", "!", "?", "--"}

NEGATION_WINDOW = 6


def _tokenize(text):
    try:
        return nltk.word_tokenize(text)
    except LookupError:
        return re.findall(r"[A-Za-z']+|[.!,?;:]", text)


def preprocess(text):
    """Tokenize, lowercase, lemmatize and apply negation scope tagging.

    Used by BOTH training and inference — they must never diverge.
    """
    tokens = _tokenize(expand_contractions(text))
    processed = []
    remaining = 0

    for token in tokens:
        token = token.lower()

        if token in PUNCTUATION or token in SCOPE_TERMINATORS:
            remaining = 0
            processed.append(token)
            continue

        if token in NEGATORS:
            remaining = NEGATION_WINDOW
            processed.append(token)
            continue

        try:
            lemma = lemmatizer.lemmatize(token)
        except LookupError:
            lemma = token
        if remaining > 0:
            processed.append("NEG_" + lemma)
            remaining -= 1
        else:
            processed.append(lemma)

    return processed


def build_vocabulary():
    """Return (words, classes, documents) built from intents.json."""
    words = []
    classes = []
    documents = []

    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            token_list = preprocess(pattern)
            words.extend(token_list)
            documents.append((token_list, intent["tag"]))
            if intent["tag"] not in classes:
                classes.append(intent["tag"])

    words = sorted(set(w for w in words if w not in PUNCTUATION))
    classes = sorted(set(classes))
    return words, classes, documents


def train_model():
    """Train and persist the classifier. Returns (words, classes, model)."""
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    words, classes, documents = build_vocabulary()

    training = []
    output = []
    out_empty = [0] * len(classes)

    for token_list, tag in documents:
        bag = [1 if word in token_list else 0 for word in words]
        output_row = list(out_empty)
        output_row[classes.index(tag)] = 1
        training.append(bag)
        output.append(output_row)

    training = np.array(training)
    output = np.array(output)

    model = Sequential()
    model.add(Dense(256, input_shape=(len(training[0]),), activation="relu"))
    model.add(Dropout(0.4))
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.4))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.4))
    model.add(Dense(len(output[0]), activation="softmax"))
    adam = Adam(learning_rate=0.001)
    model.compile(loss="categorical_crossentropy", optimizer=adam, metrics=["accuracy"])
    model.fit(training, output, epochs=300, batch_size=10, verbose=1)

    model.save(MODEL_PATH)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump((words, classes, training, output, intents_fingerprint()), f)
    print("Done")
    return words, classes, model


def load_or_train():
    """Load the saved model, retraining if it does not match intents.json.

    Vercel functions are read-only (except /tmp) and time-limited, so training
    there would fail. If no saved model is present, run without the neural net
    and let phrase overlay / sticky topic handle replies.
    """
    try:
        with open(PICKLE_PATH, "rb") as f:
            cached = pickle.load(f)
        # Older pickles have no fingerprint field and must be rebuilt.
        if len(cached) != 5 or cached[4] != intents_fingerprint():
            raise ValueError("saved model is stale")
        words, classes, training, output, _ = cached
        from tensorflow.keras.models import load_model

        model = load_model(MODEL_PATH)
        return words, classes, model
    except Exception:
        if os.environ.get("VERCEL"):
            words, classes, _documents = build_vocabulary()
            return words, classes, None
        try:
            return train_model()
        except Exception:
            words, classes, _documents = build_vocabulary()
            return words, classes, None


words, classes, model = load_or_train()


# --- Spelling correction with a protected vocabulary -------------------------
#
# The autocorrect Speller is trained on general English and mangles mental
# health terms, sometimes reversing their meaning: "unmotivated" -> "motivated",
# "demotivated" -> "motivated", "numb" -> "num", "hopelessness" ->
# "homelessness", "overthinking" -> "overlinking".
#
# Two rules prevent that:
#   1. Never correct a word the model already knows (it is in the vocabulary,
#      so correcting it can only destroy signal).
#   2. Never correct a word on the curated clinical list below, even when it is
#      out of vocabulary — dropping an unknown word is harmless, but silently
#      swapping it for its antonym is not.

PROTECTED_TERMS = {
    "anhedonia", "apathetic", "apathy", "burnout", "burnedout", "compulsions",
    "demotivated", "depersonalization", "derealization", "dissociate",
    "dissociating", "dissociation", "flashbacks", "hopeless", "hopelessness",
    "hypersomnia", "intrusive", "isolated", "listless", "meltdown", "numb",
    "numbness", "obsessive", "overthink", "overthinking", "overthought",
    "panicky", "ruminate", "ruminating", "rumination", "selfharm", "stressor",
    "stressors", "triggered", "triggering", "unmotivated", "withdrawn",
    "worthlessness",
}

WORD_RE = re.compile(r"[A-Za-z']+")

VOCABULARY = set(words)

# How often each vocabulary word appears across the training patterns, used to
# choose between equally-close spelling candidates.
VOCABULARY_FREQUENCY = Counter(
    token
    for intent in intents["intents"]
    for pattern in intent["patterns"]
    for token in preprocess(pattern)
)

ALPHABET = "abcdefghijklmnopqrstuvwxyz'"


def is_known_word(word):
    lowered = word.lower()
    if len(lowered) <= 2:
        return True
    if lowered in PROTECTED_TERMS:
        return True
    # "cant" must never be corrected to "can" — that reverses the meaning.
    # preprocess() expands these to their apostrophe form later.
    if lowered in CONTRACTION_NORMALIZATIONS:
        return True
    return lowered in VOCABULARY or lemmatizer.lemmatize(lowered) in VOCABULARY


def edits1(word):
    """All strings one edit away from word."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in ALPHABET]
    inserts = [a + c + b for a, b in splits for c in ALPHABET]
    return set(deletes + transposes + replaces + inserts)


def vocabulary_correction(word):
    """Nearest in-vocabulary word one edit away, or None.

    A bag-of-words model only benefits from a correction that lands on a word it
    actually knows, so an in-vocabulary candidate always beats whatever general
    English suggestion the Speller would make.
    """
    if len(word) < 4:
        return None
    candidates = [c for c in edits1(word) if c in VOCABULARY]
    if not candidates:
        return None
    return max(candidates, key=lambda c: VOCABULARY_FREQUENCY.get(c, 0))


def correct_spelling(message):
    """Spell-correct only the words the model does not already recognise.

    Operates word by word via re.sub so surrounding punctuation and spacing are
    preserved exactly.
    """

    def fix(match):
        word = match.group(0)
        if is_known_word(word):
            return word

        suggestion = spell(word)
        if suggestion.lower() == word.lower():
            # The Speller considers it correctly spelled, so it is a real English
            # word that simply is not in this model's small vocabulary. Leave it
            # alone — "correcting" it toward the vocabulary is how "ever" turns
            # into "never".
            return word

        candidate = vocabulary_correction(word.lower())
        # Never let a correction invent a negator that the user did not type.
        if candidate and candidate not in NEGATORS:
            return candidate
        return suggestion if suggestion.lower() not in NEGATORS else word

    return WORD_RE.sub(fix, message)


# bag of words, 0 or 1 for each word in the bag that exists in the message
def bag_of_words(message, words):
    message_word = set(preprocess(message))
    return np.array([1 if word in message_word else 0 for word in words])


# Per-conversation context, keyed by the id passed in from the route.
# Bounded so that guest conversations cannot grow it without limit.
MAX_TRACKED_CONVERSATIONS = 1000
context = OrderedDict()


def remember_context(id, value):
    context[id] = value
    context.move_to_end(id)
    while len(context) > MAX_TRACKED_CONVERSATIONS:
        context.popitem(last=False)


# predict class, return list of tuples (tag, probability)
def predict_class(message, ERROR_THRESHOLD=0.25):
    if model is None:
        return []
    bow = bag_of_words(message, words)
    res = model.predict(np.array([bow]), verbose=0)[0]
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append((classes[r[0]], r[1]))
    return return_list


FALLBACK_RESPONSE = (
    "I did not quite follow that, and I would rather ask than guess. "
    "Could you tell me a little more about what is on your mind?"
)


def intent_by_tag(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return intent
    return None


def respond_from_intent(intent, conversation_id):
    """Pick a reply and keep the old context_set used by Reiterate."""
    if intent.get("context_set"):
        remember_context(conversation_id, intent["context_set"])
    return str(random.choice(intent["responses"]))


# get response, return response
def get_response(message, id="000"):
    # Crisis detection runs first and bypasses the classifier entirely.
    crisis_matched = detect_crisis(message)
    if crisis_matched:
        return CRISIS_RESPONSE

    corrected_message = correct_spelling(message)
    results = predict_class(corrected_message)
    tag = select_intent(corrected_message, id, results, crisis_matched=False)

    if tag and tag.lower() == "reiterate":
        previous = current_topic(id)
        if previous:
            previous_intent = intent_by_tag(previous)
            if previous_intent:
                return respond_from_intent(previous_intent, id)
        if id in context:
            for tg in intents["intents"]:
                if tg.get("context_set") == context[id]:
                    return str(random.choice(tg["responses"]))
        intent = intent_by_tag(tag)
        if intent:
            return respond_from_intent(intent, id)
        return FALLBACK_RESPONSE

    intent = intent_by_tag(tag) if tag else None
    if intent:
        return respond_from_intent(intent, id)
    return FALLBACK_RESPONSE
