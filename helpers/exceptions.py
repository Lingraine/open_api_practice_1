class BankAssistantError(Exception):
    pass


class ServiceUnavailableError(BankAssistantError):
    pass


class ConfigurationError(BankAssistantError):
    pass


class TokenBudgetExceededError(BankAssistantError):
    pass
