"""Alerts: send yourself an email when the pipeline fails.

The email goes from your Gmail address to the same address. Gmail wants an "app password" for
this: a separate password for one program, which you can delete at any time.
"""
import smtplib
import ssl
from email.message import EmailMessage

from sqlalchemy import Engine, select

from f1platform.settings import Settings, settings
from f1platform.tables import log_check, log_run

GMAIL = ("smtp.gmail.com", 465)      # Gmail's post office; 465 = the encrypted door


class AlertError(Exception):
    """The email could not be sent. The text is safe to print."""


# ---------- Sending ----------

def send_email(text: str, config: Settings = settings) -> None:
    """Send the text to yourself. Its first line becomes the subject."""
    password = config.email_app_password.get_secret_value() if config.email_app_password else ""
    password = "".join(password.split())             # Google shows it with spaces in between
    if not config.email_address or not password:
        raise AlertError("Add F1_EMAIL_ADDRESS=... and F1_EMAIL_APP_PASSWORD=... to your .env file")

    message = EmailMessage()
    message["From"] = message["To"] = config.email_address
    message["Subject"] = text.splitlines()[0]
    message.set_content(text)
    try:
        real_gmail = ssl.create_default_context()     # refuse anyone who only pretends to be Gmail
        with smtplib.SMTP_SSL(*GMAIL, timeout=20, context=real_gmail) as post_office:
            post_office.login(config.email_address, password)
            post_office.send_message(message)
    except smtplib.SMTPAuthenticationError:
        raise AlertError("Gmail refused the address or the app password") from None
    except (smtplib.SMTPException, OSError) as error:
        raise AlertError(f"Gmail could not be reached ({type(error).__name__})") from None


# ---------- What went wrong? ----------

def describe_failure(engine: Engine, command: str, airflow_run_id: str) -> str:
    """Look the failure up in the logbook and put it into words."""
    title = f"🟥 F1 pipeline: {command} failed"
    with engine.connect() as connection:
        run = connection.execute(
            select(log_run)
            .where(log_run.c.command == command, log_run.c.airflow_run_id == airflow_run_id)
            .order_by(log_run.c.run_key.desc()).limit(1)).first()      # the last try
        if run is None:
            return f"{title}\nThe logbook knows nothing about it. Look at the task in Airflow."
        checks = connection.execute(
            select(log_check.c.rule, log_check.c.problems)
            .where(log_check.c.run_key == run.run_key, log_check.c.result == "fail")).all()

    lines = [f"{title} (season {run.season})" if run.season else title]
    if run.status == "running":
        lines.append("It was cut off before it could finish.")
    if run.message:
        lines.append(run.message)
    lines += [f"- {check.rule}: {check.problems}" for check in checks]
    lines.append(f"Logbook: run {run.run_key}")
    return "\n".join(lines)
