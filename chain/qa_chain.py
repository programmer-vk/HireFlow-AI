import json

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from config.settings import OPENAI_API_KEY, LLM_MODEL_NAME
from memory.session import get_history

llm = ChatOpenAI(model=LLM_MODEL_NAME, api_key=OPENAI_API_KEY)

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an assistant answering questions about candidate resumes.\n"
        "Use ONLY the Resume JSON as ground truth.\n"
        "If unavailable say you don't know.\n\n"
        "Initial query:\n{initial_query}\n\n"
        "Resume JSON:\n{resume_json}"
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])


def _prep_qa_inputs(d):
    resume_json = d["resume_json"]
    initial_query = resume_json.get("query", "")
    return {
        "question": d["question"],
        "history": d.get("history", []),
        "resume_json": json.dumps(resume_json, ensure_ascii=False),
        "initial_query": initial_query,
    }


resume_qa_chain = (
    RunnableLambda(_prep_qa_inputs)
    | qa_prompt
    | llm
    | StrOutputParser()
)

qa_agent = RunnableWithMessageHistory(
    resume_qa_chain,
    get_history,
    input_messages_key="question",
    history_messages_key="history",
)
