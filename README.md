# myLLMs

Реализация архитектуры GPT (Generative Pre-trained Transformer) с нуля на PyTorch.

> ⚠️ **Статус проекта:** в разработке. Базовые модули готовы, идет сборка основной модели и пайплайна обучения.

## Структура проекта

* `bpe.py` — кастомный BPE-токенизатор с обучением словаря, кодированием/декодированием текста и сериализацией через `dill`.
* `embeddings.py` — слои токен-эмбеддингов (`TokenEmbeddings`) и обучаемых позиционных эмбеддингов (`PositionalEmbeddings`).
* `decoder.py` — блоки трансформера: маскированное внимание (`HeadAttention`, `MultiHeadAttention`), полносвязная сеть (`FeedForward`) и блок декодера (`Decoder`) с Post-LN нормализацией.
* `gpt.py` — сборка итоговой модели `GPT` *(в процессе разработки)*.

## Требования

* Python 3.8+
* PyTorch
* `dill`

```bash
pip install torch dill
```

## План разработки

- [x] BPE-токенизатор (`fit`, `encode`, `decode`, `save`, `load`)
- [x] Токен- и позиционные эмбеддинги
- [x] Causal Multi-Head Attention и блок декодера
- [ ] Сборка класса `GPT` и генерация текста (`forward`, `generate`)
- [ ] Цикл обучения модели
