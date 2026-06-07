from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field


class Reflection(BaseModel):
    missing: Optional[str] = Field(
        default=None, description="Critique of what is missing."
    )
    superflous: Optional[str] = Field(
        default=None, description="Critique of what is superfluous."
    )


class AnswerQuestions(BaseModel):
    answer: str = Field(description="~250 word detailed answer to question.")
    reflection: Reflection = Field(description="Reflection on the answer.")
    search_queries: List[str] = Field(
        description="List of search queries to research information and improve the answer."
    )

class ReviseAnswer(BaseModel):
    references: List[str] = Field(description="Ciations motivating your updated answer")