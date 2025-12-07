def recommend_raga(mood):
    # Map moods to ragas that have audio files in `templates/audio/`.
    mapping = {
        "happy": "bageshree",
        "joyful": "bageshree",
        "calm": "yaman",
        "peaceful": "yaman",
        "sad": "darbari",
        "tired": "malkauns",
        "stressed": "asavari",
        "anxious": "asavari",
        "energetic": "bhoop",
        "angry": "malkauns",
        "romantic": "yaman"
    }

    # Default to Yaman if mood not recognized
    return mapping.get(mood, "yaman")
