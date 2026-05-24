from langchain_community.chat_message_histories import ChatMessageHistory

# Stores parsed resume results per session
_session_store = {}

# Stores chat message history per session
_history_store = {}


def get_history(session_id):
    if session_id not in _history_store:
        _history_store[session_id] = ChatMessageHistory()
    return _history_store[session_id]


def save_session(session_id, data):
    _session_store[session_id] = data


def get_session(session_id):
    return _session_store.get(session_id)


def session_exists(session_id):
    return session_id in _session_store
