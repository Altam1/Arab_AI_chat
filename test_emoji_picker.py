# test_emoji_picker.py
import emoji_picker as ep
# test_io.py
import sys, logging
print("PRINT -> stdout (begin)", flush=True)
print("PRINT -> stdout (end)")
sys.stderr.write("ERRWRITE -> stderr (one line)\\n")
logging.basicConfig(level=logging.DEBUG)
logging.getLogger(__name__).debug("LOG DEBUG (logger)")

def test_basic_pick():
    ep.reset_history()
    ep.set_seed(1)
    s = ep.pick_emoji("positive", prob=1.0)
    assert isinstance(s, str) and s != ""

def test_repeat_avoidance():
    ep.reset_history()
    ep.set_seed(2)
    picks = [ep.pick_emoji("positive", prob=1.0) for _ in range(6)]
    # should contain some variety
    assert len(set(picks)) > 1

def test_weighted_registration():
    ep.register_emojis("test", [("🧪", 10), ("⚗️", 1)], replace=True)
    ep.set_seed(3)
    assert ep.pick_emoji("test", prob=1.0) in {"🧪", "⚗️"}
