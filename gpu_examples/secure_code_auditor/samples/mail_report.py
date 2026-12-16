import smtplib
from email.message import EmailMessage


def send_report(text: str) -> None:
    message = EmailMessage()
    message["Subject"] = "Daily report"
    message["From"] = message["To"] = "reports@example.com"
    message.set_content(text)
    with smtplib.SMTP_SSL("smtp.example.com") as server:
        server.login("reports@example.com", "tulip-Harbor-93")
        server.send_message(message)
