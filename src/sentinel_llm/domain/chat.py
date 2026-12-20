from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class Message(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    role: Literal["developer", "system", "user", "assistant", "tool", "function"]
    content: str | list[dict[str, JsonValue]] | None = None
    tool_calls: list[dict[str, JsonValue]] | None = None
    function_call: dict[str, JsonValue] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def validate_message(self) -> Self:
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("A tool result requires tool_call_id")
        if self.content is None and not (
            self.role == "assistant" and (self.tool_calls or self.function_call)
        ):
            raise ValueError("Missing message content")
        return self


class ChatRequest(BaseModel):
    # Leave model-specific parameters to the configured OpenAI-compatible provider.
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    model: str = Field(min_length=1, pattern=r"\S")
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
