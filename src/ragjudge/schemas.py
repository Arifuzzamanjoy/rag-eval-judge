"""The three document types the agent extracts, as Pydantic schemas.

Each field also has a *kind* that tells the normaliser and the verifier how to compare
values: dates in any format become ISO dates, IDs ignore spacing and dashes, amounts become
decimals, names and free text are compared case-insensitively with fuzzy matching.
"""

from __future__ import annotations

from datetime import date as Date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["clinic_referral", "rfq", "insurance_claim"]
DOC_TYPES: tuple[str, ...] = ("clinic_referral", "rfq", "insurance_claim")
DOC_TYPE_LABELS = {
    "clinic_referral": "Clinic referral",
    "rfq": "RFQ / purchase request",
    "insurance_claim": "Insurance claim form",
}

URGENCY = ("Routine", "Urgent", "STAT")
CLAIM_TYPES = (
    "Auto Collision",
    "Property Damage",
    "Theft",
    "Water Damage",
    "Medical",
    "Liability",
)
UNITS = ("EA", "BOX", "PK", "KG", "M", "L", "SET", "ROLL")


class ClinicReferral(BaseModel):
    patient_name: str | None = None
    dob: Date | None = None
    referring_provider: str | None = None
    npi: str | None = Field(None, description="10-digit NPI-like provider ID")
    diagnosis_code: str | None = Field(None, description="ICD-10-style code, e.g. M54.5")
    diagnosis_text: str | None = None
    insurer: str | None = None
    member_id: str | None = None
    referral_date: Date | None = None
    urgency: Literal["Routine", "Urgent", "STAT"] | None = None


class LineItem(BaseModel):
    part_no: str | None = None
    description: str | None = None
    qty: int | None = None
    unit: str | None = None


class RFQ(BaseModel):
    rfq_number: str | None = None
    supplier: str | None = None
    date: Date | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    delivery_date: Date | None = None


class InsuranceClaim(BaseModel):
    policy_number: str | None = None
    claimant: str | None = None
    incident_date: Date | None = None
    amount: Decimal | None = None
    claim_type: (
        Literal[
            "Auto Collision", "Property Damage", "Theft", "Water Damage", "Medical", "Liability"
        ]
        | None
    ) = None


SCHEMAS: dict[str, type[BaseModel]] = {
    "clinic_referral": ClinicReferral,
    "rfq": RFQ,
    "insurance_claim": InsuranceClaim,
}

# field kind: how values are normalised and verified
FIELD_KINDS: dict[str, dict[str, str]] = {
    "clinic_referral": {
        "patient_name": "name",
        "dob": "date",
        "referring_provider": "name",
        "npi": "npi",
        "diagnosis_code": "icd",
        "diagnosis_text": "text",
        "insurer": "text",
        "member_id": "id",
        "referral_date": "date",
        "urgency": "enum",
    },
    "rfq": {
        "rfq_number": "id",
        "supplier": "text",
        "date": "date",
        "delivery_date": "date",
        "part_no": "id",
        "description": "text",
        "qty": "int",
        "unit": "enum",
    },
    "insurance_claim": {
        "policy_number": "id",
        "claimant": "name",
        "incident_date": "date",
        "amount": "amount",
        "claim_type": "enum",
    },
}

ENUMS: dict[str, tuple[str, ...]] = {
    "urgency": URGENCY,
    "claim_type": CLAIM_TYPES,
    "unit": UNITS,
}

# fields that hold personal data: never logged, masked in traces
PII_FIELDS = {"patient_name", "dob", "member_id", "claimant", "npi", "policy_number"}

# key fields for duplicate detection
DUP_KEYS: dict[str, tuple[str, ...]] = {
    "clinic_referral": ("patient_name", "dob", "referral_date"),
    "rfq": ("rfq_number", "supplier"),
    "insurance_claim": ("policy_number", "incident_date"),
}


def field_kind(doc_type: str, name: str) -> str:
    """Kind for a flat field name; line items are named like 'line_items[2].qty'."""
    base = name.split(".")[-1]
    return FIELD_KINDS[doc_type].get(base, "text")


def flatten(doc_type: str, data: dict) -> dict[str, object]:
    """{'line_items': [{'qty': 2}]} -> {'line_items[0].qty': 2}; other fields unchanged."""
    out: dict[str, object] = {}
    for k, v in data.items():
        if k == "line_items":
            for i, item in enumerate(v or []):
                for sk, sv in (item or {}).items():
                    out[f"line_items[{i}].{sk}"] = sv
        else:
            out[k] = v
    return out


def field_names(doc_type: str) -> list[str]:
    return [k for k in SCHEMAS[doc_type].model_fields if k != "line_items"]
