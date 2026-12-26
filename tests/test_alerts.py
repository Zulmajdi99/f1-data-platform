"""Tests for the alerts. A fake Gmail takes the emails, and the logbook is a SQLite database
in memory."""
import smtplib

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from f1platform import alerts, checks, cli, logbook
from f1platform.settings import Settings
from f1platform.tables import log_check, log_run, metadata

CONFIG = Settings(_env_file=None, email_address="me@example.com", email_app_password="abcd efgh")


class FakeGmail:
    """Looks like smtplib.SMTP_SSL, but only remembers the emails."""

    def __init__(self, login_error=None):
        self.emails, self.logins, self.login_error = [], [], login_error

    def __call__(self, host, port, timeout, context):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def login(self, address, password):
        self.logins.append((address, password))
        if self.login_error:
            raise self.login_error

    def send_message(self, message):
        self.emails.append(message)


@pytest.fixture
def gmail(monkeypatch):
    gmail = FakeGmail()
    monkeypatch.setattr(smtplib, "SMTP_SSL", gmail)
    monkeypatch.setattr(cli, "send_email", lambda text: alerts.send_email(text, CONFIG))
    return gmail


@pytest.fixture
def engine(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool)
    metadata.create_all(engine, tables=[log_run, log_check])
    monkeypatch.setattr(logbook, "make_engine", lambda: engine)
    monkeypatch.setattr(cli, "make_engine", lambda: engine)
    monkeypatch.setenv("AIRFLOW_CTX_DAG_RUN_ID", "tuesday")
    return engine


def test_a_failed_check_is_put_into_words(engine, gmail):
    def work():
        checks.remember_report({"one winner": [], "points": ["99 is too high"]}, "openf1", 2026)
        logbook.report_problem("Quality gate FAILED")
        return 1

    logbook.run_logged("silver-openf1", 2026, work)
    assert cli.main(["alert", "--task", "silver_openf1", "--run-id", "tuesday"]) == 0
    [email] = gmail.emails
    assert email["From"] == email["To"] == "me@example.com"
    assert email["Subject"] == "🟥 F1 pipeline: silver-openf1 failed (season 2026)"
    assert email.get_content().splitlines()[1:] == [
        "Quality gate FAILED", "- points: 99 is too high", "Logbook: run 1"]


def test_a_run_that_was_cut_off(engine):
    logbook.start_run("jolpica", 2026)
    assert "cut off" in alerts.describe_failure(engine, "jolpica", "tuesday")


def test_a_run_that_is_not_in_the_logbook(engine):
    assert "knows nothing" in alerts.describe_failure(engine, "jolpica", "tuesday")


def test_postgresql_is_off_but_the_email_still_goes_out(gmail, monkeypatch):
    def refuse():
        raise OperationalError("SELECT 1", {}, Exception("refused"))

    monkeypatch.setattr(cli, "make_engine", refuse)
    assert cli.main(["alert", "--task", "silver", "--run-id", "tuesday"]) == 0
    assert "Is PostgreSQL running?" in gmail.emails[0].get_content()


def test_the_test_email(gmail, capsys):
    assert cli.main(["alert", "--test"]) == 0
    assert gmail.logins == [("me@example.com", "abcdefgh")]      # without the spaces
    assert "Email sent" in capsys.readouterr().out


@pytest.mark.parametrize(("error", "advice"), [
    (smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted"), "app password"),
    (TimeoutError(), "could not be reached"),
])
def test_gmail_problems_are_explained(gmail, capsys, error, advice):
    gmail.login_error = error
    assert cli.main(["alert", "--test"]) == 1
    out = capsys.readouterr().out
    assert advice in out
    assert "abcd" not in out                                     # never show the password


def test_missing_settings_give_advice():
    with pytest.raises(alerts.AlertError, match="F1_EMAIL_APP_PASSWORD"):
        alerts.send_email("hello", Settings(_env_file=None, email_address="", email_app_password=""))
