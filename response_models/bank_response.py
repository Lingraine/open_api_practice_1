from pydantic import BaseModel
from typing import Literal


class BankResponse(BaseModel):
    answer: str
    is_banking: bool
    category: Literal[
        "account",
        "transfer",
        "interest_rate",
        "fees",
        "other_banking",
        "unrelated"
    ]
    needs_more_information: bool