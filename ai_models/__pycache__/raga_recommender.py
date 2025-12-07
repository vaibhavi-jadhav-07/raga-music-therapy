def recommend_raga(mood):
    mapping = {
        "happy": "desh",
        "joyful": "desh",
        "calm": "yaman",
        "peaceful": "yaman",
        "sad": "todi",
        "tired": "todi",
        "stressed": "asavari",
        "anxious": "asavari",
        "energetic": "bhairavi",
        "angry": "malkauns",
        "romantic": "pilu"
    }

    return mapping.get(mood, "yaman")   # default
