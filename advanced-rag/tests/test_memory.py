from langchain_core.messages import AIMessage, HumanMessage

from rag_core.memory.conversation import ConversationMemory


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_window_trims_oldest_turns():
    memory = ConversationMemory(max_turns=4, ttl_seconds=3600)
    for i in range(6):
        memory.append("s1", "user" if i % 2 == 0 else "assistant", f"turn {i}")
    turns = memory.get_turns("s1")
    assert len(turns) == 4
    assert turns[0].content == "turn 2"
    assert turns[-1].content == "turn 5"


def test_ttl_evicts_stale_sessions():
    clock = FakeClock()
    memory = ConversationMemory(max_turns=10, ttl_seconds=100, now_fn=clock)
    memory.append("stale", "user", "hello")
    clock.now += 101
    memory.append("fresh", "user", "hi")
    assert memory.get_turns("stale") == []
    assert len(memory.get_turns("fresh")) == 1
    assert memory.active_sessions() == 1


def test_history_maps_to_langchain_messages():
    memory = ConversationMemory()
    memory.append("s", "user", "question")
    memory.append("s", "assistant", "answer")
    messages = memory.get_messages("s")
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert messages[1].content == "answer"


def test_sessions_are_isolated_and_clearable():
    memory = ConversationMemory()
    memory.append("a", "user", "for a")
    memory.append("b", "user", "for b")
    assert [t.content for t in memory.get_turns("a")] == ["for a"]
    memory.clear("a")
    assert memory.get_turns("a") == []
    assert len(memory.get_turns("b")) == 1


def test_rejects_unknown_role():
    memory = ConversationMemory()
    try:
        memory.append("s", "system", "nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unsupported role")
