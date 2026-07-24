"""Email alert helper.

Configure credentials through environment variables. Never commit passwords or app
passwords to source control.
"""

import os
import smtplib
from email.message import EmailMessage


def sendmail(message: str) -> None:
    recipient = os.getenv("ALERT_EMAIL_TO")
    sender = os.getenv("ALERT_EMAIL_FROM")
    password = os.getenv("ALERT_EMAIL_PASSWORD")

    if not all([recipient, sender, password]):
        raise RuntimeError(
            "Email settings are missing. Set ALERT_EMAIL_TO, ALERT_EMAIL_FROM, "
            "and ALERT_EMAIL_PASSWORD before running the alert feature."
        )

    email = EmailMessage()
    email["To"] = recipient
    email["From"] = sender
    email["Subject"] = "No Mask Detected"
    email.set_content(message)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(email)

    print("Email alert sent successfully.")
