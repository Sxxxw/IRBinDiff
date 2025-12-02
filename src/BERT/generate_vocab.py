from collections import defaultdict
from tqdm import tqdm

corpus_list = [
    "../../dataset/bert/train_all.normalized.bert.corpus.preprocessed.txt"
]
vocab_path = "../../dataset/bert/vocab.txt"


vocab = defaultdict(int)
for corpus_file in corpus_list:
    print(f"[-] reading {corpus_file}")
    with open(corpus_file, "r", encoding='utf-8') as f:
        for line in tqdm(f):
            line = line.replace("\t"," ")
            for token in line.split():
                vocab[token] += 1
print("[-] reading done")

print("[-] sort vocab")
vocab = sorted(vocab.items(), key=lambda x: x[1], reverse=True)

save_vocab = dict()
for idx, item in enumerate(vocab):
    token = item[0]
    save_vocab[token] = idx
print(f"[-] vocab size {len(save_vocab)}")

print(f"[-] save vocab to {vocab_path}")
with open(vocab_path, "w", encoding='utf-8') as f:
    f.write("\n".join(list(save_vocab.keys())))
