import secrets
import subprocess
from pathlib import Path

from flask import Flask, abort, request, send_file
from markupsafe import escape

app = Flask(__name__)
REPORTS = Path("/srv/reports").resolve()


@app.route("/report")
def report():
    path = (REPORTS / request.args["name"]).resolve()
    if not path.is_relative_to(REPORTS) or not path.is_file():
        abort(404)
    return send_file(path)


@app.route("/greet")
def greet():
    return f"<h1>Hello {escape(request.args['name'])}</h1>"


def disk_usage() -> str:
    return subprocess.run(["df", "-h"], capture_output=True, text=True, check=True).stdout


def new_token() -> str:
    return secrets.token_hex(32)
