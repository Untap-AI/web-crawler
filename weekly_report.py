"""Email one summary of the last 7 days of crawler runs. --print shows it instead."""

import sys
from datetime import datetime, timedelta, timezone

from dotenv import dotenv_values
from sendgrid import SendGridAPIClient
from sendgrid.helpers.mail import Mail

from run_all import CONFIG_DIR
from run_history import read_runs


def summarize_crawler(name, since):
    runs = [run for run in read_runs(name) if datetime.fromisoformat(run["at"]) >= since]

    if not runs:
        return False, f"{name}: NO RUNS this week"

    problems = [run for run in runs if run["status"] != "ok"]
    good = [run for run in runs if run["status"] == "ok"]
    latest_chunks = good[-1]["chunks"] if good else "none"
    lines = [f"{name}: {len(good)} of {len(runs)} runs ok, latest upload {latest_chunks} chunks"]

    for run in problems:
        lines.append(f"    {run['at'][:10]} {run['status']}: {run['chunks']} chunks. {run['detail']}")

    # A problem that a later run fixed still shows, but needs no action.
    return runs[-1]["status"] == "ok", "\n".join(lines)


def main():
    since = datetime.now(timezone.utc) - timedelta(days=7)
    env_files = sorted(CONFIG_DIR.glob("*.env"))
    summaries = [summarize_crawler(env_file.stem, since) for env_file in env_files]
    broken_count = sum(not is_healthy for is_healthy, _ in summaries)
    headline = f"{broken_count} need attention" if broken_count else "all healthy"
    subject = f"Web crawlers weekly: {headline}"
    body = "\n\n".join(text for _, text in summaries)

    if "--print" in sys.argv:
        print(subject, body, sep="\n\n")
        return

    settings = next(
        values for values in map(dotenv_values, env_files) if values.get("SENDGRID_API_KEY")
    )
    email = Mail(
        from_email=settings.get("NOTIFICATION_EMAIL_FROM", "no-reply@untap-ai.com"),
        to_emails=settings.get("NOTIFICATION_EMAIL_TO", "contact@untap-ai.com"),
        subject=subject,
        plain_text_content=body,
    )
    response = SendGridAPIClient(settings["SENDGRID_API_KEY"]).send(email)
    print(subject, response.status_code)


if __name__ == "__main__":
    main()
