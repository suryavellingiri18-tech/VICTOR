"""Combinatorial positive (2,000+) and negative (500+) phrase generators for tests/router/."""

from __future__ import annotations

from typing import Any

_DEVICE_SYNS = ("pc", "laptop", "computer")
_POLITE_WRAPS = ("", "please ", "hey victor ", "can you ", "victor ")
_TAIL_PUNCT = ("", "?", " please")


def generate_positive_cases() -> list[tuple[str, str, str, dict[str, Any]]]:
    """Generate ~2,500+ deterministic positive reflex and parameter-extraction phrases."""
    cases: list[tuple[str, str, str, dict[str, Any]]] = []
    seen: set[str] = set()

    def add(phrase: str, route: str, intent: str, args: dict[str, Any] | None = None) -> None:
        key = phrase.strip().lower()
        if key not in seen:
            seen.add(key)
            cases.append((phrase, route, intent, dict(args or {})))

    # 1. Mail domain (~360 variations)
    mail_verbs = ("check", "summarize", "read", "show", "get")
    mail_mods = ("", "recent ", "latest ", "unread ", "new ")
    mail_nouns = ("emails", "email", "mail", "inbox")
    for v in mail_verbs:
        for dev in ("", *(f"{d}'s " for d in _DEVICE_SYNS)):
            for m in mail_mods:
                for n in mail_nouns:
                    add(f"{v} my {dev}{m}{n}", "REFLEX", "mail.summary")
    for s_verb in ("emails from", "any emails from", "check emails from", "find emails from", "show emails from"):
        for sender in ("Alice", "Bob Smith", "Priya", "GitHub", "Billing", "HR Team"):
            add(f"{s_verb} {sender}", "REFLEX", "mail.search", {"sender": sender, "query": ""})
    for kw in ("invoice", "flight", "meeting notes", "deploy report", "interview", "budget"):
        for p in ("search my emails for", "search emails for", "find in my emails for", "look in my inbox for"):
            add(f"{p} {kw}", "REFLEX", "mail.search", {"query": kw, "sender": ""})

    # 2. RAG domain (~600 variations with pc/laptop/computer parity)
    rag_nouns = ("documents", "docs", "files", "notes")
    rag_topics = ("Quarterly Budget", "Architecture Spec", "Design Notes", "Sprint Plan", "Release Checklist")
    for wrap in ("", "please ", "can you "):
        for noun in rag_nouns:
            for kw in rag_topics:
                for dev in ("", *(f"{d}'s " for d in _DEVICE_SYNS)):
                    add(f"{wrap}search my {dev}{noun} for {kw}", "REFLEX", "rag.search", {"query": kw})
                add(f"{wrap}find {kw} in my {noun}", "REFLEX", "rag.search", {"query": kw})
        for noun in rag_nouns:
            for dev in ("", *(f"{d}'s " for d in _DEVICE_SYNS)):
                add(f"{wrap}check my {dev}{noun}", "AMBIGUOUS", "ambiguous.rag_search")
                add(f"{wrap}search my {dev}{noun}", "AMBIGUOUS", "ambiguous.rag_search")
                add(f"{wrap}index my {dev}{noun}", "REFLEX", "rag.index")
                add(f"{wrap}reindex my {dev}{noun}", "REFLEX", "rag.index")

    # 3. System Info (~480 variations across pc/laptop/computer parity)
    for wrap in _POLITE_WRAPS:
        for dev in _DEVICE_SYNS:
            add(f"{wrap}check my {dev}'s battery", "REFLEX", "system.info", {"metric": "battery"})
            add(f"{wrap}what's my {dev}'s battery level", "REFLEX", "system.info", {"metric": "battery"})
            add(f"{wrap}is my {dev} plugged in", "REFLEX", "system.info", {"metric": "battery"})
            add(f"{wrap}is my {dev} charging", "REFLEX", "system.info", {"metric": "battery"})
            add(f"{wrap}check my {dev}'s cpu usage", "REFLEX", "system.info", {"metric": "cpu"})
            add(f"{wrap}check my {dev}'s ram usage", "REFLEX", "system.info", {"metric": "ram"})
            add(f"{wrap}check my {dev}'s memory usage", "REFLEX", "system.info", {"metric": "ram"})
            add(f"{wrap}check my {dev}'s gpu usage", "REFLEX", "system.info", {"metric": "gpu"})
            add(f"{wrap}check my {dev}'s disk space", "REFLEX", "system.info", {"metric": "disk"})
            add(f"{wrap}what's my {dev}'s storage space", "REFLEX", "system.info", {"metric": "disk"})
            add(f"{wrap}{dev} uptime", "REFLEX", "system.info", {"metric": "uptime"})
            add(f"{wrap}{dev} stats", "REFLEX", "system.info", {"metric": "all"})
            add(f"{wrap}lock my {dev}", "REFLEX", "system.lock", {})
            add(f"{wrap}lock the {dev}", "REFLEX", "system.lock", {})
        add(f"{wrap}network status", "REFLEX", "system.info", {"metric": "network"})
        add(f"{wrap}wifi status", "REFLEX", "system.info", {"metric": "network"})
        add(f"{wrap}what's my ip", "REFLEX", "system.info", {"metric": "ip"})
        add(f"{wrap}system status", "REFLEX", "system.status", {})
        add(f"{wrap}run doctor", "REFLEX", "system.doctor", {})
        add(f"{wrap}what's the weather", "REFLEX", "weather.check", {})

    # 4. Media Transport (~480 variations)
    media_targets = ("that", "it", "this", "the song", "the track", "the music", "playback", "song", "track", "music")
    for wrap in ("", "please ", "hey victor "):
        for verb in ("pause", "resume", "unpause", "play"):
            add(f"{wrap}{verb}", "REFLEX", "audio.media", {"action": "play_pause"})
            for tgt in media_targets:
                add(f"{wrap}{verb} {tgt}", "REFLEX", "audio.media", {"action": "play_pause"})
        for tgt in ("that", "it", "this", "the song", "the track", "the music", "music", "playback"):
            add(f"{wrap}stop {tgt}", "REFLEX", "audio.media", {"action": "play_pause"})
        for tgt in ("", " that", " it", " this", " one", " the song", " the track", " track", " song"):
            add(f"{wrap}skip{tgt}", "REFLEX", "audio.media", {"action": "next"})
            add(f"{wrap}next{tgt}", "REFLEX", "audio.media", {"action": "next"})
        for tgt in ("", " that", " it", " this", " one", " song", " track", " the song", " the track"):
            add(f"{wrap}replay{tgt}", "REFLEX", "audio.media", {"action": "prev"})
            add(f"{wrap}previous{tgt}", "REFLEX", "audio.media", {"action": "prev"})
            add(f"{wrap}prev{tgt}", "REFLEX", "audio.media", {"action": "prev"})
        for act, phrases in (
            ("shuffle", ("shuffle", "shuffle music", "shuffle songs", "toggle shuffle")),
            ("repeat", ("repeat", "repeat song", "repeat the song", "toggle repeat")),
        ):
            for p in phrases:
                add(f"{wrap}{p}", "REFLEX", "audio.media", {"action": act})

    # 5. Volume & Mute (~450 variations)
    for wrap in ("", "please ", "can you ", "victor "):
        for lvl in (0, 10, 15, 25, 30, 40, 50, 65, 75, 80, 90, 100):
            add(f"{wrap}volume {lvl}", "REFLEX", "audio.volume", {"action": "set", "level": lvl})
            add(f"{wrap}volume to {lvl}", "REFLEX", "audio.volume", {"action": "set", "level": lvl})
            add(f"{wrap}set volume {lvl}", "REFLEX", "audio.volume", {"action": "set", "level": lvl})
            add(f"{wrap}set volume to {lvl}%", "REFLEX", "audio.volume", {"action": "set", "level": lvl})
        for p in ("turn it up", "volume up", "louder", "make it louder", "raise volume", "raise the volume"):
            add(f"{wrap}{p}", "REFLEX", "audio.volume", {"action": "up"})
        for p in ("turn it down", "volume down", "quieter", "softer", "make it quieter", "lower volume", "lower the volume"):
            add(f"{wrap}{p}", "REFLEX", "audio.volume", {"action": "down"})
        for dev in ("", " that", " it", " this", " audio", " sound", " volume", *(f" my {d}" for d in _DEVICE_SYNS)):
            add(f"{wrap}mute{dev}", "REFLEX", "audio.mute", {"mute": True})
            add(f"{wrap}unmute{dev}", "REFLEX", "audio.mute", {"mute": False})
        for mic_p in ("mute the mic", "mute mic", "mute microphone", "mute my mic"):
            add(f"{wrap}{mic_p}", "REFLEX", "audio.mute", {"mute": True, "target": "mic"})
        for mic_p in ("unmute the mic", "unmute mic", "unmute microphone", "unmute my mic"):
            add(f"{wrap}{mic_p}", "REFLEX", "audio.mute", {"mute": False, "target": "mic"})

    # 6. Vision & Camera Feed (~220 variations)
    for wrap in _POLITE_WRAPS:
        for feat in ("hand tracking", "gestures", "vision", "camera"):
            add(f"{wrap}turn on {feat}", "REFLEX", "vision.control", {"enabled": True})
            add(f"{wrap}turn off {feat}", "REFLEX", "vision.control", {"enabled": False})
            add(f"{wrap}enable {feat}", "REFLEX", "vision.control", {"enabled": True})
            add(f"{wrap}disable {feat}", "REFLEX", "vision.control", {"enabled": False})
            add(f"{wrap}{feat} on", "REFLEX", "vision.control", {"enabled": True})
            add(f"{wrap}{feat} off", "REFLEX", "vision.control", {"enabled": False})
        for feed_n in ("camera feed", "video feed", "webcam feed"):
            add(f"{wrap}show {feed_n}", "REFLEX", "vision.feed", {"show_feed": True})
            add(f"{wrap}hide {feed_n}", "REFLEX", "vision.feed", {"show_feed": False})
            add(f"{wrap}{feed_n} on", "REFLEX", "vision.feed", {"show_feed": True})
            add(f"{wrap}{feed_n} off", "REFLEX", "vision.feed", {"show_feed": False})

    return cases


def generate_negative_cases() -> list[str]:
    """Generate 500+ adversarial conversational, embedded-noun, and negated sentences that must NOT trigger REFLEX."""
    negatives: list[str] = []
    seen: set[str] = set()

    def add(s: str) -> None:
        low = s.strip().lower()
        if low not in seen:
            seen.add(low)
            negatives.append(s)

    base_sentences = [
        "I don't have time for this",
        "the time flew by",
        "I need to lock in my focus today",
        "turn the page",
        "that's a cool song",
        "don't check my emails",
        "please don't check my emails",
        "never check my inbox on weekends",
        "do not pause the music right now",
        "don't mute the volume during the presentation",
        "don't unmute my microphone yet",
        "please do not lock the screen yet",
        "don't turn off hand tracking",
        "show me the weather",
        "show latest news",
        "show chrome",
        "what is a good memory from childhood",
        "memory bandwidth matters in deep learning",
        "human memory works in fascinating stages",
        "check the date on that PDF agreement sometime",
        "we ran out of time at the end of the meeting",
        "the battery of tests took two hours",
        "how does a lithium ion battery degrade over cycles",
        "how does cpu branch prediction work",
        "explain the difference between gpu cores and cpu cores",
        "what happens when a browser runs out of ram",
        "that camera lens captures great bokeh",
        "the vision statement of this startup is ambitious",
        "why do people repeat patterns in history",
        "shuffle the deck of cards in Python",
        "skip ahead in this novel to chapter four",
        "we should resume our road trip after lunch",
        "pause and think carefully before replying",
        "volume of a sphere is four thirds pi r cubed",
        "sound travels slower in air than in water",
        "mute swans swim calmly across the lake",
        "the doctor prescribed rest for two days",
        "what's the ip protocol version 6 header size",
        "uptime guarantees in cloud SLAs are four nines",
        "disk scheduling algorithms avoid starvation",
        "why did the weather patterns shift last decade",
        "network topology diagrams help debug routing",
        "open source communities thrive on peer review",
        "launch velocity depends on orbital altitude",
        "close reading of poetry reveals hidden metaphors",
        "turn left at the next intersection after the bridge",
        "lock and key models explain enzyme specificity",
    ]
    for b in base_sentences:
        add(b)

    negation_prefixes = (
        "don't",
        "do not",
        "please don't",
        "never",
        "you shouldn't",
        "we must not",
        "avoid",
        "try not to",
        "remember not to",
        "nobody wants you to",
    )
    negated_actions = (
        "check my emails",
        "pause the song",
        "skip the track",
        "mute the volume",
        "unmute the microphone",
        "lock my laptop",
        "turn on hand tracking",
        "hide the camera feed",
        "index my documents",
        "run doctor",
        "check battery level",
        "turn up the volume",
    )
    for pref in negation_prefixes:
        for act in negated_actions:
            add(f"{pref} {act}")

    conversational_frames = (
        "I wonder why someone wrote {} in the essay",
        "explain the physics concept behind {}",
        "write a short Python story mentioning {}",
        "why is {} such a common idiom in English",
        "my friend joked about {} during dinner yesterday",
        "in mathematics {} means something completely different",
        "could someone explain {} in simple terms for a beginner",
        "how does a movie scene illustrate {}",
        "tell me a historical fact related to {}",
        "summarize an article that talks about {}",
    )
    embedded_topics = (
        "saving time under pressure",
        "short-term human memory",
        "battery degradation in EVs",
        "camera shutter mechanics",
        "cpu cache coherence",
        "gpu shader pipelines",
        "sound wave interference",
        "mute colors in minimalism",
        "turning the page cleanly",
        "locking in daily focus",
        "weather fronts over oceans",
        "network packet congestion",
        "disk fragmentation patterns",
        "document archival formats",
        "email etiquette across teams",
        "volume of a cylinder",
        "open source governance",
        "uptime engineering culture",
        "gesture recognition theory",
        "music theory intervals",
        "doctor visit scheduling",
        "system architecture diagrams",
        "playlist shuffle randomness",
        "loopback ip packets",
        "status symbols in sociology",
        "repeat motifs in jazz",
        "launch windows in rocketry",
        "closing arguments in debate",
        "hibernation biology in bears",
        "power grid load balancing",
        "calendar date conventions",
        "local file systems history",
        "speaker impedance matching",
        "microphone polar patterns",
        "bright screen ergonomics",
        "track cycling aerodynamics",
        "songwriting chord progressions",
    )
    for frame in conversational_frames:
        for topic in embedded_topics:
            add(frame.format(topic))

    return negatives
