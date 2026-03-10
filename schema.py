"""
schema.py
---------
Pydantic v2 models for the bookkeeping transaction response.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    type: Literal[
        "sale",
        "expense",
        "mixed_personal_business",
        "cash_in",
        "cash_out",
        "other",
    ] = Field(
        ...,
        description="Type of the financial transaction.",
    )
    currency: str = Field(
        default="EUR",
        description="ISO 4217 currency code. Almost always EUR.",
    )
    amount_business: Optional[float] = Field(
        default=None,
        description="Amount attributed to the business (EUR). Null if unknown.",
    )
    amount_personal: Optional[float] = Field(
        default=None,
        description="Amount attributed to personal use (EUR). Null if not applicable.",
    )
    date: Optional[str] = Field(
        default=None,
        description="Transaction date as YYYY-MM-DD string. Null if not mentioned.",
    )
    counterparty: Optional[str] = Field(
        default=None,
        description="Name of the vendor, client, or payer. Null if unknown.",
    )
    payment_method: Optional[Literal["card", "cash", "bank_transfer"]] = Field(
        default=None,
        description="How the payment was made. Null if not mentioned.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Bookkeeping category, e.g. 'atk-kulut', 'matkakulut', 'myynti'.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Short free-text description of the transaction.",
    )
    needs_receipt_photo: bool = Field(
        ...,
        description=(
            "True when a receipt photo should be stored for this transaction "
            "(typically expenses above 10 EUR)."
        ),
    )
    receipt_status: Literal["not_provided", "provided", "not_needed"] = Field(
        ...,
        description=(
            "Current status of the receipt: "
            "'not_provided' if receipt is needed but not yet uploaded, "
            "'provided' if already supplied, "
            "'not_needed' for small amounts or non-expense types."
        ),
    )


class TransactionResponse(BaseModel):
    transaction: Transaction = Field(
        ...,
        description="Structured bookkeeping transaction object.",
    )
    confirmation_message_fi: str = Field(
        ...,
        description=(
            "Short, friendly Finnish confirmation message for the user. "
            "Must remind the user to attach a receipt photo if "
            "needs_receipt_photo is True and receipt_status is 'not_provided'."
        ),
    )
