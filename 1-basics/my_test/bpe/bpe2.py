import regex as re
import os
from collections import defaultdict


def read_file(path: str) -> str:
    with open(path, "r", encoding='utf-8') as f:
        return f.read()

def init_vocab(special_tokens: list[str]) -> tuple[dict[int, bytes], dict[bytes, int]]:
    id2tok: dict[int, bytes] = {}
    tok2id: dict[bytes, int] = {}

    token_id = 0
    
    for st in special_tokens:
        st_byte = st.encode('utf-8')
        id2tok[token_id] = st_byte
        tok2id[st_byte] = token_id
        token_id += 1

    for i in range(256):
        id2tok[token_id] = bytes([i])
        tok2id[bytes([i])] = token_id
        token_id += 1

    return id2tok, tok2id

def get_pairs_freqs(word_freqs: dict[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    '''
    统计相邻字节对子频次
    '''

    pairs_freqs = defaultdict(int)

    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue

        for i in range(len(word)-1):
            pair = (word[i], word[i+1])
            pairs_freqs[pair] = pairs_freqs.get(pair, 0) + freq

    return pairs_freqs

def merge_word(pair: tuple[bytes, bytes], word_freqs: dict[tuple[bytes, ...], int]):
    '''
    合并 word_freqs 中的 pair

    word_freqs = {(b'l', b'o', 'w'): 3, (b'n', b'e', b'w'): 2, (b'y', b'e', b'a', b'r'): 2}
    pair = (b'l', b'o')

    ->

    new_word_freqs = {(b'lo', 'w'): 3, (b'n', b'e', b'w'): 2, (b'y', b'e', b'a', b'r'): 2}

    
    '''
    new_word_freqs = defaultdict(int)

    for word, freq in word_freqs.items():
        if len(word) < 2:
            new_word_freqs[word] = freq
            continue

        new_word = []
        i = 0
        while i < len(word):
            if i < len(word)-1 and word[i] == pair[0] and word[i+1] == pair[1]:
                new_word.append(pair[0] + pair[1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        new_word_freqs[tuple(new_word)] = freq

    return new_word_freqs


def multi_split(input_str: str, special_tokens: list[str]) -> list[str]:
    '''
    '''
    if not special_tokens:
        return [input_str]

    # 先给 special_tokens 排序，按长度降序，避免短的 token 被长的 token 包含
    special_tokens_desc = sorted(special_tokens, key=lambda x: len(x), reverse=True)

    pat = "|".join(re.escape(st) for st in special_tokens_desc)

    parts = []
    last = 0
    for m in re.finditer(pat, input_str):
        chunk = input_str[last:m.start()]
        parts.append(chunk)
        last = m.end()

    if last < len(input_str):
        parts.append(input_str[last:])

    return [p for p in parts if p]


'''
byte-level BPE 训练内部步骤：

1. 读取 `input_path` 全部文本，转成 utf-8 bytes
2. 初始化词表：
   - 先分配 id 给 special_tokens（转 bytes）
   - 然后 0~255 分配给所有单字节 `bytes([i])`
3. 统计初始所有单词（这里的单词是按 GPT2 正则预切分后的 piece，每个 piece 拆成字节列表），统计频次字典
4. 循环：
   - 统计所有相邻字节对子的频次
   - 取最高频 pair
   - 添加进 merges 列表
   - 合并 vocab 里的序列
   - 新增这个合并得到的子词到 vocab、分配新 id
   - 直到 `len(vocab) == vocab_size` 停止
5. return `vocab, merges`
'''
def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"input_path not found: {input_path}")

    min_vocab_size = len(special_tokens) + 256
    if vocab_size < min_vocab_size:
        raise ValueError(f"vocab_size must be >= {min_vocab_size}")

    merges = []
    id2tok, tok2id = init_vocab(special_tokens)

    with open(input_path, "r", encoding='utf-8') as f:
        input_str = f.read()

    # 按照特殊字符切分， 去掉特殊字符
    input_sec = multi_split(input_str, special_tokens)

    word_freqs = defaultdict(int)
    # 每段进行 find PAT
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for sec in input_sec:
        # 用 re.finditer 
        for match in re.finditer(PAT, sec):
            word = match.group()
            word_byte_seq = tuple(bytes([b]) for b in word.encode('utf-8'))
            # 统计所有单词的频次
            word_freqs[word_byte_seq] += 1

    # print(f"初始单词频次: {word_freqs}")

    train_epoch = vocab_size - min_vocab_size
    for i in range(train_epoch):
        # 统计相邻字节对子频次
        pairs = get_pairs_freqs(word_freqs)
        if not pairs:
            break

        # 取最高频，有一样的，按照顺序取第一个
        # best_pair = max(pairs, key=pairs.get)
        # best_pair, freq = max(pairs.items(), key=lambda x: (x[1], x[0]))
        best_pair = max(pairs, key=lambda x: (pairs[x], x))

        # 添加进 merges 列表
        merges.append(best_pair)

        # 合并 freqs 里的序列， 把所有的 best 合并起来
        word_freqs = merge_word(best_pair, word_freqs)

        # 新增这个合并得到的子词到 vocab、分配新 id
        id2tok[len(id2tok)] = best_pair[0] + best_pair[1]

        # print(f"================= 第 {i} 轮 =======================")
        # print(f'best: {best_pair}')
        # print(f'word_freqs: {word_freqs}')
    
    return id2tok, merges

if __name__ == "__main__":
    test_corpus_text1 = "low low low new new new year year"
    test_corpus_text = "some text that i'll pre-tokenize"

    tmp_txt_path = "./bpe_train.txt"
    with open(tmp_txt_path, "w", encoding="utf-8") as f:
        f.write(test_corpus_text)

    target_vocab_size = 264
    specials = ["<|endoftext|>"]


    vocab, merges = run_train_bpe(
        input_path=tmp_txt_path,
        vocab_size=target_vocab_size,
        special_tokens=specials,
    )


    print("=== vocab (id -> bytes) ===")
    for tid, tok_bytes in list(vocab.items())[:15]:
        print(tid, tok_bytes)
    print("......")
    for tid, tok_bytes in list(vocab.items())[256:]:
        print(tid, tok_bytes)
    
    print("\n=== merges rules ===")
    for m in merges:
        print(m)

    with open("vocab.txt", "w", encoding="utf-8") as f:
        for tid, tok_bytes in vocab.items():
            line = f"{tid} {tok_bytes}\n"
            f.write(line)

    with open("merges.txt", "w", encoding="utf-8") as f:
        for m in merges:
            line = f"{m[0]} {m[1]}\n"
            f.write(line)



