from langchain_core.runnables import RunnableLambda

from retrieval.query_expander import multi_query_ext
from retrieval.hybrid_search import hybrid_query
from retrieval.reranker import reranker_crossencoder
from prompt.loader import load_prompt, render_prompt
from models.resume import resume_parser
from langchain_openai import ChatOpenAI
from config.settings import OPENAI_API_KEY, LLM_MODEL_NAME, PROMPT_PATH

llm = ChatOpenAI(model=LLM_MODEL_NAME, api_key=OPENAI_API_KEY)


def _start(user_q):
    return {"query": user_q}


def _extract_answer(answer_obj):
    content = getattr(answer_obj, "content", answer_obj)
    return str(content).strip()


final_chain = (
    RunnableLambda(_start)

    .assign(
        multi_query=RunnableLambda(lambda q: multi_query_ext(q["query"]))
    )

    .assign(
        results=RunnableLambda(lambda q: hybrid_query(q["multi_query"]))
    )

    .assign(
        re_ranked_results=RunnableLambda(
            lambda q: reranker_crossencoder(q["query"], q["results"])
        )
    )

    .assign(
        prompt_temp=RunnableLambda(lambda q: load_prompt(PROMPT_PATH))
    )

    .assign(
        render_prompt=RunnableLambda(
            lambda q: render_prompt(q["prompt_temp"], q["multi_query"], q["re_ranked_results"])
        )
    )

    .assign(
        output=RunnableLambda(lambda q: llm.invoke(q["render_prompt"]))
    )

    .assign(
        answer_raw=RunnableLambda(lambda q: _extract_answer(q["output"]))
    )

    .assign(
        answer_parsed=RunnableLambda(lambda d: resume_parser.parse(d["answer_raw"]))
    )
)
