import subprocess
from pathlib import Path

import requests
from flask import Flask, request, send_file

app = Flask(__name__)
STORE = Path("/srv/store")


@app.route("/preview")
def preview():
    return requests.get(request.args["url"], timeout=5).text


@app.route("/notes")
def read_note():
    with open(STORE / request.args["name"], encoding="utf-8") as note:
        return note.read()


@app.route("/thumbnail", methods=["POST"])
def thumbnail():
    size = request.form["size"]
    subprocess.run(f"convert in.png -resize {size} out.png", shell=True, check=True)
    return send_file("out.png")


@app.route("/hello")
def hello():
    return "<h1>Hello " + request.args["name"] + "</h1>"
