from typing import List, Optional
from pydantic import BaseModel

from langchain_core.output_parsers import PydanticOutputParser


class ResumeItem(BaseModel):
    resume_id: str
    filename: Optional[str] = None
    link: Optional[str] = None
    jd_relevance: float
    profile_summary: str
    key_skills: List[str] = []
    risks_or_flags: List[str] = []


class ResumeResponse(BaseModel):
    query: str
    resumes: List[ResumeItem]


resume_parser = PydanticOutputParser(pydantic_object=ResumeResponse)
