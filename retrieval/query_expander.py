from langchain_openai import ChatOpenAI
from config.settings import OPENAI_API_KEY, LLM_MODEL_NAME

llm = ChatOpenAI(model=LLM_MODEL_NAME, api_key=OPENAI_API_KEY)


def multi_query_ext(user_query):
    prompt = f"""
    Imagine you are helping retrieve the most suitable candidate resumes.

    Write 3 variations based on the user query.

    Return only the rewritten queries.

    query:
    {user_query}
    """

    resp = llm.invoke(prompt)
    content = getattr(resp, "content", resp)
    final_query = user_query + "\n" + content

    return final_query
