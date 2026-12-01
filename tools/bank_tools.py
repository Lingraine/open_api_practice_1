BANK_FEES = {
    "Japan": 200,
    "USA": 1500,
    "Germany": 1200,
}


def get_transfer_fee(country: str) -> dict:
    fee = BANK_FEES.get(country)

    if fee is None:
        return {
            "status": "not_found",
            "country": country,
        }

    return {
        "status": "success",
        "country": country,
        "fee": fee,
        "currency": "JPY",
    }
