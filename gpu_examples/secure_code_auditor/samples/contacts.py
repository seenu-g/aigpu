import csv
import os

FILE_NAME = "contacts.csv"
contacts = []


def load():
    if os.path.exists(FILE_NAME):
        with open(FILE_NAME, newline="") as file:
            contacts.extend(csv.reader(file))


def save():
    with open(FILE_NAME, "w", newline="") as file:
        csv.writer(file).writerows(contacts)


def find(name):
    for contact in contacts:
        if contact[0] == name:
            return contact
    return None


load()
while True:
    choice = input("(a)dd, (f)ind, (q)uit: ")
    if choice == "a":
        contacts.append([input("Name: "), input("Phone: ")])
        save()
    elif choice == "f":
        print(find(input("Name: ")))
    elif choice == "q":
        break
