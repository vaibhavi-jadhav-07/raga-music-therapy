from emotion_predictor import predict_mood_candidates

samples = [
    "I feel romantic",
    "I am stressed and have so much work",
    "I'm so happy and excited today!",
    "Feeling calm and relaxed",
    "I'm furious and angry right now",
    "I feel tired and exhausted",
]

more = [
    "I'm focused and in the zone",
    "I feel nostalgic about my childhood",
    "I am hopeful about the future",
    "I'm confused about which job to choose",
    "This meeting is so boring",
    "I feel serene and peaceful"
]

samples.extend(more)

for s in samples:
    c = predict_mood_candidates(s, top_n=3)
    print(f"{s!r} -> {c}")
