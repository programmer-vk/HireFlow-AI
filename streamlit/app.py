import sys
import os
from io import BytesIO

# Add the project root to Python path so all modules can be found
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from pypdf import PdfReader
from agent.handler import handle_user_message

# ---------------- Page Config ----------------
st.set_page_config(page_title="HireFlow", page_icon="🎯", layout="wide")


# ---------------- Sidebar ----------------
def render_sidebar():
    st.sidebar.header("Navigation")

    if st.sidebar.button("🏠 Main Page", use_container_width=True):
        st.session_state.page = "main"

    if st.sidebar.button("💬 Chat", use_container_width=True):
        st.session_state.page = "chat"

    if st.sidebar.button("➕ New Session", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.session_id = None
        st.session_state.page = "chat"
        st.rerun()


# ---------------- Upload Section ----------------
def extract_pdf_text(uploaded_file):
    reader = PdfReader(BytesIO(uploaded_file.getvalue()))
    pages = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text.strip())

    return "\n\n".join(pages).strip()


def build_resume_upload_message(files):
    resume_sections = []

    for file in files:
        try:
            text = extract_pdf_text(file)
        except Exception as exc:
            st.warning(f"Could not read {file.name}: {exc}")
            continue

        if not text:
            st.warning(f"No text could be extracted from {file.name}")
            continue

        resume_sections.append(f"Filename: {file.name}\n\n{text}")

    if not resume_sections:
        return None

    return (
        "Parse and shortlist the following uploaded resumes:\n\n"
        + "\n\n---\n\n".join(resume_sections)
    )


def render_upload_section():
    st.header("📂 Add Resumes")

    files = st.file_uploader(
        "Select PDF resumes",
        type="pdf",
        accept_multiple_files=True
    )

    if files:
        st.success(f"{len(files)} file(s) selected")

        if st.button("Process Resumes", use_container_width=True):
            upload_message = build_resume_upload_message(files)

            if upload_message:
                if "chat_history" not in st.session_state:
                    st.session_state.chat_history = []

                st.session_state.chat_history.append(
                    {
                        "role": "user",
                        "content": f"Uploaded {len(files)} resume file(s) for processing."
                    }
                )

                with st.spinner("Reading resumes..."):
                    out = handle_user_message(upload_message)
                    st.session_state.session_id = out["session_id"]
                    bot_reply = out["response"]

                st.session_state.chat_history.append(
                    {"role": "assistant", "content": bot_reply}
                )
                st.session_state.page = "chat"
                st.rerun()


# ---------------- Search Section ----------------
def render_search_section():
    st.header("🔍 Search Candidates")

    with st.form("search_form"):
        job_title = st.text_input("Job Title")
        job_desc = st.text_area("Job Description")
        skills = st.text_area("Required Skills")
        top_k = st.slider("Results", 3, 10, 5)

        submitted = st.form_submit_button("Find Candidates")

    if submitted:
        st.success(f"Searching for {job_title} (mock results)")


# ---------------- Chat Page ----------------
def render_chat_page():
    st.header("💬 HireFlow Chat")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_msg = st.chat_input("Ask about resumes...")

    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})

        with st.spinner("Thinking..."):
            session_id = st.session_state.get("session_id")
            out = handle_user_message(user_msg, session_id=session_id)
            st.session_state.session_id = out["session_id"]
            bot_reply = out["response"]

        st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})
        st.rerun()


# ---------------- Main ----------------
def main():
    st.title("HireFlow")

    if "page" not in st.session_state:
        st.session_state.page = "main"

    render_sidebar()

    if st.session_state.page == "chat":
        render_chat_page()
    else:
        col1, col2 = st.columns(2)
        with col1:
            render_upload_section()
        with col2:
            render_search_section()


if __name__ == "__main__":
    main()
