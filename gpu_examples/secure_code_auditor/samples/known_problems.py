"""Deliberately unsafe code for testing the auditor. Never run or copy this."""
import os
import pickle
import sqlite3

from flask import Flask, request, send_file

app = Flask(__name__)


@app.route("/ping")
def ping():
    return str(os.system("ping -c 1 " + request.args["host"]))


@app.route("/user")
def user():
    db = sqlite3.connect("app.db")
    rows = db.execute(f"SELECT * FROM users WHERE name = '{request.args['name']}'")
    return str(rows.fetchall())


@app.route("/load", methods=["POST"])
def load():
    return str(pickle.loads(request.data))


@app.route("/download")
def download():
    return send_file("/srv/files/" + request.args["path"])
