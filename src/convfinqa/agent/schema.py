"""Pydantic schema for the ConvFinQA dataset records.

Mirrors the schema documented in `dataset.md`. Only the fields the agent
actually consumes are strictly required; the rest are kept for completeness so
a record round-trips without loss.
"""

from pydantic import BaseModel, Field


class Document(BaseModel):
    pre_text: str = Field(description="The text before the table in the document")
    post_text: str = Field(description="The text after the table in the document")
    table: dict[str, dict[str, float | str | int]] = Field(
        description="The table of the document, column-major: {column: {row: value}}"
    )

class Dialogue(BaseModel):
    conv_questions: list[str] = Field(description="The questions in the conversation")
    conv_answers: list[str] = Field(description="The gold answer for each question turn")
    turn_program: list[str] = Field(description="The DSL turn program for each turn")
    executed_answers: list[float | str] = Field(
        description="The gold program execution result for each turn"
    )
    qa_split: list[bool] = Field(description="Source FinQA question per turn (0/1)")

class Features(BaseModel):
    num_dialogue_turns: int
    has_type2_question: bool
    has_duplicate_columns: bool
    has_non_numeric_values: bool

class ConvFinQARecord(BaseModel):
    id: str = Field(description="The id of the record")
    doc: Document = Field(description="The document")
    dialogue: Dialogue = Field(description="The conversational dialogue")
    features: Features = Field(description="Derived features about the record")
