import uuid

from langchain_community.chat_message_histories import ChatMessageHistory

from chain.retrieval_chain import final_chain
from chain.qa_chain import qa_agent
from memory.session import get_history, save_session, get_session, session_exists


def handle_user_message(user_input, session_id=None):
    if session_id is None:
        session_id = str(uuid.uuid4())

    # First message in session — run the full retrieval pipeline
    if not session_exists(session_id):
        out = final_chain.invoke(user_input)
        parsed = out["answer_parsed"]

        save_session(session_id, parsed.model_dump())

        resumes = get_session(session_id).get("resumes", [])

        lines = [f"Parsed {len(resumes)} resumes.\n", "Shortlisted resumes:\n"]
        for r in resumes:
            filename = r.get("filename") or r["resume_id"]
            rel = float(r.get("jd_relevance", 0.0))
            lines.append(f"- {filename} (relevance = {rel:.2f})")

        return {
            "session_id": session_id,
            "response": "\n".join(lines)
        }

    # Follow-up question — use the QA agent with memory
    cfg = {"configurable": {"session_id": session_id}}

    response = qa_agent.invoke(
        {
            "question": user_input,
            "resume_json": get_session(session_id)
        },
        config=cfg
    )

    return {
        "session_id": session_id,
        "response": response
    }
