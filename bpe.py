import dill

class BPE():
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def fit(self, text):
        tokens_vocab = sorted(set(text))
        corpus = list(text)
        while len(tokens_vocab) < self.vocab_size:
            freqs = {} #словарь чтобы запоминать частоту каждой встреченной пары
            max_freq = -1
            most_freq_pair = (None, None)
            
            # найти самую частую пару
            for pair in zip(corpus, corpus[1:]):
                freqs[pair] = freqs.get(pair, 0) + 1
                if freqs[pair] > max_freq:
                    max_freq = freqs[pair]
            if not freqs:
                break
            for pair in freqs:
                if freqs[pair] == max_freq:
                    most_freq_pair = pair
                    break

            # объединить все вхождения самой частой пары + добавить эту пару в словарь токенов
            new_corpus = []
            i = 0
            while i < len(corpus):
                if i < len(corpus) - 1 and (corpus[i], corpus[i + 1]) == most_freq_pair:
                    new_corpus.append(corpus[i] + corpus[i + 1])
                    i += 2
                else:
                    new_corpus.append(corpus[i])
                    i += 1         
            corpus = new_corpus
            tokens_vocab.append("".join(most_freq_pair))

        # создать на уровне экземпляра класса два словаря для перевода токенов в id и наоборот
        self.id2token = {num:tokens_vocab[num] for num in range(self.vocab_size)} 
        self.token2id = {tokens_vocab[num]:num for num in range(self.vocab_size)}

    def encode(self, text):
        token_ids = []
        i = 0
        while i < len(text):
            max_len = 0
            max_token = None
            for token in self.token2id:
                if text.startswith(token, i) and len(token) > max_len:
                    max_len = len(token)
                    max_token = token
            token_ids.append(self.token2id[max_token])
            i += max_len
        return token_ids

    def decode(self, token_ids):
        return "".join([self.id2token[id] for id in token_ids])

    def save(self, filename):
        with open(filename, 'wb') as f:
            dill.dump(self, f)
        print(f"Объект сохранён в {filename}")

    @classmethod
    def load(cls, filename):
        with open(filename, 'rb') as f:
            obj = dill.load(f)
                
        print(f"Объект загружен из {filename}")
        return obj