from src.gemini_live.echo_filter import could_be_echo, is_echo, is_tag_only

RECENT = [
    "So, what were we chatting about before I went full scammer mode, yaar? My brain was getting a bit scrambled there for a second!",
    "Huh? What was that, bhai? You just throwing random numbers at me now?",
]


def test_his_old_line_coming_back_is_an_echo():
    text = "Huh? What was that, bhai? You just throwing random numbers at me now?"
    assert could_be_echo("Huh? What was", RECENT, False)
    assert is_echo(text, RECENT, False)
    assert is_echo(RECENT[0], RECENT, False)


def test_real_user_speech_is_not_an_echo():
    for text in ("What did you just say to me?", "Can you just start uncontrollably laughing?", "Okay, go back to normal."):
        assert not could_be_echo(text, RECENT, True)
        assert not is_echo(text, RECENT, True)


def test_short_overlap_is_never_dropped():
    assert could_be_echo("Huh?", RECENT, False)
    assert not is_echo("Huh?", RECENT, False)


def test_sound_tag_only_counts_while_he_is_talking():
    assert is_tag_only("[laughs uncontrollably]")
    assert not is_tag_only("[laughs] haha what")
    assert is_echo("[laughs uncontrollably]", RECENT, True)
    assert not is_echo("[laughs uncontrollably]", RECENT, False)
