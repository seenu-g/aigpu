def write_lines(file_name, lines):
    file = open(file_name, "w")
    for line in lines:
        file.write(line + "\n")
    file.close()


def copy(source_name, target_name):
    source = open(source_name)
    target = open(target_name, "w")
    target.write(source.read())
    source.close()
    target.close()


write_lines("cities.txt", ["Chennai", "Pune", "Delhi"])
copy("cities.txt", "cities_copy.txt")
