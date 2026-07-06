from rag_core.privacy.pii import PIIMasker, luhn_valid


def test_masks_email():
    masker = PIIMasker()
    assert (
        masker.mask("contact jane.doe@example.com for access")
        == "contact [REDACTED_EMAIL] for access"
    )


def test_masks_phone():
    masker = PIIMasker()
    out = masker.mask("call me at +1 415-555-0134 tomorrow")
    assert "[REDACTED_PHONE]" in out
    assert "415" not in out


def test_short_numbers_are_not_phone():
    masker = PIIMasker()
    assert masker.mask("the budget is 2000 dollars") == "the budget is 2000 dollars"


def test_masks_ssn():
    masker = PIIMasker()
    assert masker.mask("SSN 123-45-6789 on file") == "SSN [REDACTED_SSN] on file"


def test_masks_valid_credit_card_only():
    masker = PIIMasker()
    assert luhn_valid("4111111111111111")
    assert (
        masker.mask("card 4111 1111 1111 1111 expires soon")
        == "card [REDACTED_CREDIT_CARD] expires soon"
    )


def test_masks_ip_address():
    masker = PIIMasker()
    assert masker.mask("host at 10.20.30.40") == "host at [REDACTED_IP_ADDRESS]"


def test_idempotent():
    masker = PIIMasker()
    once = masker.mask("mail bob@corp.io")
    assert masker.mask(once) == once


def test_disabled_passthrough():
    masker = PIIMasker(enabled=False)
    text = "mail bob@corp.io"
    assert masker.mask(text) == text
