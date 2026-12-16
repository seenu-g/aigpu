import sys
from urllib.request import urlopen


def count_words(url):
    with urlopen(url) as page:
        return len(page.read().decode("utf-8").split())


if __name__ == "__main__":
    print(count_words(sys.argv[1]))
