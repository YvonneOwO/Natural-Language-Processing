import re
import string
from collections import Counter, defaultdict


def read_vocabulary(filename):
  """
  Reads in a given file specified by "filename" and processes it
  by removing punctuation, forcing lowercase, splits into
  individual words, and removes the numbers that might appear in
  the text.
  Args:
  filename: the name of the file to be processed
  Returns:
  text.
  A list of words in the order in which they appeared in the
  """
  # 1. Read file
  with open(filename, encoding="utf-8") as f:
    text = f.read()

  # 2. Lowercase
  text = text.lower()

  # 3. Remove punctuation
  text = text.translate(str.maketrans("", "", string.punctuation))

  # 4. Split into words
  words = text.split()

  # 5. Remove digits
  clean_words = []
  for w in words:
    w = re.sub(r"\d+", "", w)
    if w:
      clean_words.append(w)

  # 6. Count frequency and sort
  freq = Counter(clean_words)
  sorted_words = [word for word, count in freq.most_common()]

  return sorted_words


def process_data(word_list):
  """
  Builds any data structure or model from a list of words.
  Args:
  words: A list of words.
  Returns:
  Any_data_structure_you_like
  """
  prefix_map = defaultdict(list)

  # word_list is already sorted by frequency (from Q1),
  # so the first words we add are the most common.
  for word in word_list:
    # Skip empty word (just in case)
    if not word:
      continue

    # Add the word to all its prefixes
    for i in range(1, len(word) + 1):
      p = word[:i]

      # Keep only top 10 to save memory and time
      if len(prefix_map[p]) < 10:
        prefix_map[p].append(word)

  return prefix_map

def autocomplete_word(prefix, model_or_data_structure):
  """
  Returns a list of words starting with the given prefix. This list
  is sorted in order of the frequency (probability) of the words.
  Args:
  prefix: The prefix to search for.
  model_or_data_structure: model or data, considering the frequency
  of word occurrence.
  Returns:
  A list of ten most-common words starting with the prefix.
  """
  # Corner case
  if prefix is None:
    return []

  prefix = prefix.lower().strip()
  if prefix == "":
    return []

  return model_or_data_structure.get(prefix, [])


if __name__ == "__main__":
    filename = "shakespeare-edit.txt"
    word_list = read_vocabulary(filename)
    model = process_data(word_list)

    print("Top 20 words:", word_list[:20])
    print("prefix='th':", autocomplete_word("th", model))
    print("prefix='love':", autocomplete_word("love", model))
    print("prefix='xyz':", autocomplete_word("xyz", model))