"""Read-only local SQLite FTS5 mail cache & Gmail readonly client package (Stage 7B-2)."""

from core.mail.client import (
    ALLOWED_GMAIL_SCOPES,
    DEFAULT_MAIL_CONFIG_DIR,
    DEFAULT_MAIL_CREDENTIALS_PATH,
    DEFAULT_MAIL_TOKEN_PATH,
    GMAIL_READONLY_SCOPE,
    ReadOnlyGmailClient,
    resolve_mail_config_paths,
    validate_readonly_scopes,
)
from core.mail.store import DEFAULT_MAIL_DB_PATH, MAX_BODY_CHARS, MailStore

__all__ = [
    "ALLOWED_GMAIL_SCOPES",
    "DEFAULT_MAIL_CONFIG_DIR",
    "DEFAULT_MAIL_CREDENTIALS_PATH",
    "DEFAULT_MAIL_DB_PATH",
    "DEFAULT_MAIL_TOKEN_PATH",
    "GMAIL_READONLY_SCOPE",
    "MAX_BODY_CHARS",
    "MailStore",
    "ReadOnlyGmailClient",
    "resolve_mail_config_paths",
    "validate_readonly_scopes",
]
