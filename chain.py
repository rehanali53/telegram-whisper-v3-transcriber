"""
chain.py
--------
LangChain LCEL chain that converts a Finnish speech transcript into a
structured bookkeeping `TransactionResponse` using a chat model (OpenAI by
default).

Pipeline:
    prompt | chat_model | JsonOutputParser  →  TransactionResponse
"""

from __future__ import annotations

import json
import logging
import os

from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

from schema import Transaction, TransactionResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """Olet kirjanpitoavustaja Turkuun sijoittuneelle yksityiselle \
elinkeinonharjoittajalle (toiminimi), joka käyttää Holvi-pankkia \
liiketoimintansa hallinnointiin. Yrityksessä on yksi henkilö.

Saat syötteenä epämuodollisen suomenkielisen äänimuistiinpanon litteraatin, \
jossa yrittäjä kertoo kulusta, myynnistä, käteisestä tai muusta \
taloustoimesta.

Tehtäväsi on palauttaa AINOASTAAN validi JSON-objekti, joka vastaa täysin \
alla olevaa skeemaa. Älä lisää selityksiä tai markdown-koodiblokeja.

=== JSON-SKEEMA ===
{{
  "transaction": {{
    "type": "sale" | "expense" | "mixed_personal_business" | "cash_in" | "cash_out" | "other",
    "currency": "EUR",
    "amount_business": <float tai null>,
    "amount_personal": <float tai null>,
    "date": "<YYYY-MM-DD>" | null,
    "counterparty": "<myyjä/asiakas/maksaja>" | null,
    "payment_method": "card" | "cash" | "bank_transfer" | null,
    "category": "<kirjanpitokategoria>" | null,
    "description": "<lyhyt kuvaus>" | null,
    "needs_receipt_photo": <true | false>,
    "receipt_status": "not_provided" | "provided" | "not_needed"
  }},
  "confirmation_message_fi": "<lyhyt ystävällinen suomenkielinen vahvistusviesti>"
}}

=== KENTTIEN OHJEET ===
- type: Luokittele toimenpide; jos kulu on osittain yksityinen ja osittain \
  liiketoimintaan liittyvä, käytä "mixed_personal_business".
- amount_business: Liiketoimintaan liittyvä osuus euroina. Null jos ei tiedossa.
- amount_personal: Yksityiskäyttöön menevä osuus euroina. Null jos ei sovelleta.
- date: Toimenpiteen päivämäärä YYYY-MM-DD-muodossa litteraatista, jos mainittu. \
  Muuten null.
- counterparty: Vastapuolen nimi (myymälä, asiakas, jne.), jos mainittu.
- payment_method: Maksutapa, jos se selvisi litteraatista. Muuten null.
- category: Kirjanpitokategoria suomeksi, esim. "atk-kulut", "matkakulut", \
  "toimistotarvikkeet", "myynti", "edustuskulut", "puhelin". \
  Null jos ei sovi mihinkään.
- description: Lyhyt (max 1 lause) kuvaus toimenpiteestä.
- needs_receipt_photo: true jos kyseessä on yli 10 euron kulu tai jos \
  verottaja tyypillisesti vaatii tositteen; muuten false.
- receipt_status: "not_provided" jos tositetta ei ole vielä toimitettu, \
  "provided" jos käyttäjä mainitsee, että hänellä on kuitti, \
  "not_needed" jos kuittia ei tarvita.
- confirmation_message_fi: Lyhyt (1–3 lausetta), ystävällinen \
  suomenkielinen vahvistus kirjauksesta. Jos needs_receipt_photo on true \
  ja receipt_status on "not_provided", muistuta ystävällisesti \
  kuittivalokuvan lisäämisestä.

Palauta VAIN JSON. Ei markdown-koodiblokeja, ei lisäselityksiä.
"""

# ---------------------------------------------------------------------------
# Build the LCEL chain
# ---------------------------------------------------------------------------

def _build_chain():
    """Construct and return the LCEL chain (prompt | model | parser)."""

    model_name: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))

    chat_model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(_SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template("{transcript}"),
        ]
    )

    # JsonOutputParser returns a plain dict; we validate it into our Pydantic model
    # inside parse_transaction() so errors surface cleanly.
    parser = JsonOutputParser()

    return prompt | chat_model | parser


# Module-level chain singleton; created lazily on first call so that the
# module can be imported even before OPENAI_API_KEY is set (e.g. in tests).
_chain = None


def _get_chain():
    global _chain
    if _chain is None:
        _chain = _build_chain()
    return _chain


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_transaction(transcript: str) -> TransactionResponse:
    """Run the LCEL chain on a Finnish transcript and return a TransactionResponse.

    Parameters
    ----------
    transcript:
        Raw Finnish text from the Whisper transcription step.

    Returns
    -------
    TransactionResponse
        Validated Pydantic model with the structured transaction and the
        Finnish confirmation message.

    Raises
    ------
    ValueError
        If the model responds with malformed JSON or a schema that does not
        match ``TransactionResponse``.
    """
    chain = _get_chain()

    logger.debug("Sending transcript to LLM: %s", transcript)
    raw: dict = chain.invoke({"transcript": transcript})
    logger.debug("Raw LLM response dict: %s", json.dumps(raw, ensure_ascii=False))

    try:
        result = TransactionResponse.model_validate(raw)
    except Exception as exc:
        logger.error("Schema validation failed: %s\nRaw dict: %s", exc, raw)
        raise ValueError(f"LLM returned invalid schema: {exc}") from exc

    return result
