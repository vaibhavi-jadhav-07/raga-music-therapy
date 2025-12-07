import os
import re
import json
from datetime import datetime
try:
    # Prefer sentence-transformers based semantic matching (no training required)
    from sentence_transformers import SentenceTransformer, util
    _ST_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
except Exception:
    _ST_MODEL = None

try:
    import joblib
except Exception:
    joblib = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def clean_text(text):
    text = (text or '').strip()
    text = re.sub(r'\s+', ' ', text)
    return text


# Small set of example phrases per mood; used with embeddings to do nearest-neighbor
_MOOD_EXAMPLES = {
    'happy': [
        'I feel great and joyful', 'I am happy and cheerful', 'I am delighted and excited',
        'I am smiling and upbeat', 'Today is a wonderful day', 'I feel light and content'
    ],
    'sad': [
        'I feel down and sad', 'I am crying and depressed', 'I feel lonely and unhappy',
        'My mood is low', 'I am grieving', 'I feel heavy and tearful'
    ],
    'calm': [
        'I am relaxed and calm', 'Feeling peaceful and serene', 'I am at ease',
        'Everything feels quiet and still', 'I am breathing slowly and relaxed', 'I feel centered'
    ],
    'stressed': [
        'I am stressed and worried', 'I feel tense and anxious', 'I am overwhelmed',
        'Too many tasks and deadlines', 'I can\'t focus because of stress', 'My mind is racing'
    ],
    'energetic': [
        'I feel energetic and pumped', 'I am full of energy and active', 'I want to move and dance',
        'I feel lively and motivated', 'Ready to exercise or start a project', 'I have lots of stamina'
    ],
    'angry': [
        'I am angry and frustrated', 'I feel irritated and furious', 'I want to shout',
        'I am mad and upset', 'I feel outraged', 'I am boiling with anger'
    ],
    'romantic': [
        'I feel romantic and loving', 'I am affectionate and warm', 'I feel love and attraction',
        'I am in love', 'I have a crush', 'I want to be close to someone', 'I feel affectionate and tender',
        'I am thinking about someone special', 'I feel butterflies in my stomach'
    ],
    'tired': [
        'I am tired and exhausted', 'I feel sleepy and drained', 'I need rest',
        'My energy is low', 'I can\'t keep my eyes open', 'I need to sleep or rest'
    ],
    'anxious': [
        'I feel anxious and nervous', 'My heart is racing', 'I am worried about things',
        'I feel uneasy and tense', 'I keep imagining bad outcomes', 'I have nervous thoughts'
    ],
    'joyful': [
        'I feel joyful and jubilant', 'I am celebrating and happy', 'Filled with joy',
        'I am ecstatic and elated', 'This is a moment of triumph', 'I am overjoyed'
    ],
    'focused': [
        'I am focused and concentrated', 'I can concentrate for long periods', 'Deep in the zone',
        'Working with clarity and focus', 'Fully engaged and attentive'
    ],
    'nostalgic': [
        'I am feeling nostalgic and sentimental', 'Remembering old times fondly', 'I miss the past',
        'Thinking about childhood memories', 'I feel wistful'
    ],
    'hopeful': [
        'I feel hopeful and optimistic', 'Looking forward to the future', 'I believe things will get better',
        'I have a positive expectation', 'Feeling encouraged'
    ],
    'confused': [
        'I feel confused and unsure', 'I am puzzled about what to do', 'My thoughts are muddled',
        'I don\'t know which choice to make', 'Feeling uncertain'
    ],
    'bored': [
        'I am bored and uninterested', 'This is dull and repetitive', 'I don\'t feel stimulated',
        'I want something engaging', 'Feeling apathetic'
    ],
    'serene': [
        'I feel serene and tranquil', 'Complete inner peace', 'A gentle calmness inside',
        'My mind is clear and untroubled'
    ]
}


def _build_example_embeddings():
    """Create embeddings for example phrases grouped by mood."""
    if not _ST_MODEL:
        return None
    mood_embeddings = {}
    for mood, texts in _MOOD_EXAMPLES.items():
        emb = _ST_MODEL.encode(texts, convert_to_tensor=True)
        mood_embeddings[mood] = emb
    return mood_embeddings


_MOOD_EMBED = _build_example_embeddings()


def predict_mood_candidates(text, top_n=3, min_score=0.32, margin=0.06, log_low=True):
    """Return top-N mood candidates with similarity scores.

    Returns a list of dicts: [{"emotion": mood, "score": float}, ...]
    """
    text = clean_text(text)
    if not text:
        return []

    low = text.lower()
    # quick keyword overrides — return a strong single candidate
    kw_map = [
        (('romant','love','crush','date','affection','affectionate'), 'romantic'),
        (('stres','anxio','overwhelm','panic','worri'), 'stressed'),
        (('focus','focused','concentrat','zone'), 'focused'),
        (('nostalg','remember','miss the','memori','wistful'), 'nostalgic'),
        (('hope','optimis','looking forward','encourag'), 'hopeful'),
        (('confus','unsure','puzzl','uncertain'), 'confused'),
        (('bore','boring','dull','uninterest','apathet'), 'bored'),
        (('serene','tranquil','tranquill','inner peace'), 'serene'),
        (('angri','angry','furious','mad','irrit'), 'angry'),
        (('tired','exhaust','sleepy','drain'), 'tired'),
        (('happy','joy','delight','glad','cheer'), 'happy')
    ]
    for kws, mood in kw_map:
        if any(k in low for k in kws):
            candidates = [{"emotion": mood, "score": 1.0}]
            # pad with calm and happy if available
            if mood != 'calm':
                candidates.append({"emotion": 'calm', "score": 0.2})
            if mood != 'happy':
                candidates.append({"emotion": 'happy', "score": 0.15})
            return candidates[:top_n]

    # Use embeddings if available
    if _ST_MODEL and _MOOD_EMBED is not None:
        query_emb = _ST_MODEL.encode(text, convert_to_tensor=True)
        scores_list = []
        for mood, emb in _MOOD_EMBED.items():
            scores = util.cos_sim(query_emb, emb)
            score = float(scores.max())
            scores_list.append((mood, score))
        scores_list.sort(key=lambda x: x[1], reverse=True)
        candidates = [{"emotion": m, "score": s} for m, s in scores_list[:top_n]]

        best_score = candidates[0]['score'] if candidates else 0.0
        second_score = candidates[1]['score'] if len(candidates) > 1 else 0.0

        # log low-confidence if requested
        if log_low and (best_score < min_score or (best_score - second_score) < margin):
            try:
                log_path = os.path.join(BASE_DIR, 'low_confidence.log')
                entry = {"time": datetime.utcnow().isoformat() + 'Z', "text": text, "candidates": candidates}
                with open(log_path, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass

        return candidates

    # Fallback: legacy joblib model
    if joblib is not None:
        try:
            model = joblib.load(os.path.join(BASE_DIR, 'emotion_model.pkl'))
            vectorizer = joblib.load(os.path.join(BASE_DIR, 'vectorizer.pkl'))
            x = vectorizer.transform([text])
            label = model.predict(x)[0]
            return [{"emotion": label, "score": 1.0}]
        except Exception:
            pass

    # Last-resort keyword matching
    low = text.lower()
    fallbacks = []
    if any(w in low for w in ('happy','joy','delight','glad')):
        fallbacks.append({"emotion": 'happy', "score": 1.0})
    if any(w in low for w in ('sad','down','depress','lonely')):
        fallbacks.append({"emotion": 'sad', "score": 1.0})
    if any(w in low for w in ('calm','peace','relax','seren')):
        fallbacks.append({"emotion": 'calm', "score": 1.0})
    if any(w in low for w in ('stress','anxio','worry','tense')):
        fallbacks.append({"emotion": 'stressed', "score": 1.0})
    if any(w in low for w in ('energi','pump','active')):
        fallbacks.append({"emotion": 'energetic', "score": 1.0})
    if fallbacks:
        return fallbacks[:top_n]

    return [{"emotion": 'calm', "score": 0.5}]


def predict_mood(text):
    """Backward-compatible: return best mood string."""
    c = predict_mood_candidates(text, top_n=1, log_low=False)
    return c[0]['emotion'] if c else ''
