import string
import unicodedata

import torch

allowed_characters = string.ascii_letters + ".,;" + "_"
n_letters = len(allowed_characters)

def unicodeToAscii(s):
    return " ".join(
        c for c in unicodedata.normalize("NFD", s) 
        if unicodedata.category(c) != "Mn"
        and c in allowed_characters
    )


def letterToIndex(letter):
    if letter not in allowed_characters:
        return allowed_characters.find("_")
    else:
        return allowed_characters.find(letter)

def lineToTensor(line):
    tensor = torch.zeros(len(line), 1, n_letters)
    for li, letter in enumerate(line):
        tensor[li][0][letterToIndex(letter)] = 1
    return tensor
