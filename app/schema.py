"""Data shapes: what the model returns and what the user submits.

BillExtraction is sent to the model as the response schema. The field
descriptions are read by the model, so they work as per-field instructions.
Field order matters: the model fills fields in this order, so it writes the
mailing address first and then looks specifically for the supply-point one,
and it writes the label it found before the value it copies.
"""

from pydantic import BaseModel, Field


class BillExtraction(BaseModel):
    """What the model extracts. More than the form needs, so code can cross-check."""

    is_electricity_bill: bool = Field(
        description=(
            "True if the document is a Greek electricity bill. A combined "
            "electricity and gas bill counts if it has an electricity supply. "
            "False for water, phone, gas-only bills or any other document."
        )
    )
    provider: str | None = Field(
        description="The electricity supplier that issued the bill, e.g. ΔΕΗ, nrg, Protergia."
    )
    full_name: str | None = Field(
        description="Full name of the account holder (δικαιούχος), exactly as printed."
    )

    mailing_address: str | None = Field(
        description=(
            "Street and number of the address the bill is posted to "
            "(the recipient block), without postal code or city."
        )
    )
    mailing_postal_code: str | None = Field(
        description="Postal code (ΤΚ) of the mailing address, as printed."
    )
    mailing_city: str | None = Field(
        description="City or area of the mailing address, as printed."
    )

    supply_address_label: str | None = Field(
        description=(
            "The printed label of the supply-point address, copied exactly, "
            "e.g. 'Διεύθυνση Παροχής'. Null if no address is labelled as the supply point."
        )
    )
    supply_address_line: str | None = Field(
        description=(
            "The whole address of the SUPPLY POINT (the property that uses the "
            "electricity) exactly as printed, on one line: street, number, postal "
            "code, city. Null if no address is labelled as the supply point."
        )
    )
    supply_address: str | None = Field(
        description=(
            "The street-and-number part of supply_address_line, copied without "
            "any change. Null if supply_address_line is null."
        )
    )
    supply_postal_code: str | None = Field(
        description=(
            "The postal code (ΤΚ) part of supply_address_line, copied without "
            "any change. Null if supply_address_line is null."
        )
    )
    supply_city: str | None = Field(
        description=(
            "The city or area part of supply_address_line, copied without any "
            "change. Null if supply_address_line is null."
        )
    )

    supply_number_label: str | None = Field(
        description="The printed label next to the supply number, copied exactly, e.g. 'Αριθμός Παροχής'."
    )
    supply_number: str | None = Field(
        description=(
            "The electricity supply number (αριθμός παροχής) exactly as printed, "
            "including spaces and dashes."
        )
    )


class BillForm(BaseModel):
    """The form the user reviews and submits: the five fields of the assignment."""

    full_name: str = Field(min_length=1)
    address: str = Field(min_length=1)  # street and number of the supply point
    postal_code: str = Field(min_length=1)
    city: str = Field(min_length=1)
    supply_number: str = Field(min_length=1)
