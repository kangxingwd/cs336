
from typing import Iterable, Iterator
import regex as re
import time

from cs336_basics.bpe import PAT, dec      # 复用正则；from_files 还要用 dec

class Tokenizer():
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None=None):
        # 从给定词表、合并列表和（可选的）特殊 token 列表构建分词器。
        self.vocab: dict[int, bytes] = vocab
        self.merges: list[tuple[bytes, bytes]] = merges
        self.special_tokens: list[str] | None = special_tokens or []

        self.tok2id = {tok: tid for tid, tok in vocab.items()}

        # 特殊字符不在此表就补进去
        for st in self.special_tokens:
            st_b = st.encode("utf-8")
            if st_b not in self.tok2id:
                self.tok2id[st_b] = len(self.vocab)
                self.vocab[len(self.vocab)] = st_b
        self.special_ids = {st: self.tok2id[st.encode('utf-8')] for st in self.special_tokens}

        # ranks, 用于快速确认先合并谁，
        self.ranks = {pair: i for i, pair in enumerate(merges)}

        # 创建特殊字符切分正则
        self._special_token_split_re = None
        if self.special_tokens:
            alts = "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True))
            # 分组的时候保留分隔符即特殊字符
            self._special_token_split_re = re.compile(f"({alts})")

        # 
        self._cache = {}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None=None):
        # 类方法，从序列化的词表和合并列表（与你 BPE 训练代码输出的格式相同）以及（可选的）特殊 token 列表构建并返回一个 Tokenizer。
        vocab = {}
        with open(vocab_filepath, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tid, tok = line.rstrip("\n").split("\t", 1)
                    vocab[int(tid)] = dec(tok)
        merges = []
        with open(merges_filepath, encoding="utf-8") as f:
            for line in f:
                fs = line.rstrip("\n").split("\t")
                if len(fs) == 2:                           # 顺手跳过空行/#version 头
                    merges.append((dec(fs[0]), dec(fs[1])))
        return cls(vocab, merges, special_tokens)


    def _encode_piece(self, piece: str, use_cache: bool = True) -> tuple[int, ...]:
        '''
        把 piece 编码为 token ID 序列。 piece 不包含特殊字符; 

        例子：
            piece = 'abc'
            merges = [(b'b', b'c'), (b'a', b'b')]
            ranks = {(b'b', b'c'): 0, (b'a', b'b'): 1}
        '''
        if use_cache:
            hit = self._cache.get(piece)
            if hit is not None:
                return hit

        data = piece.encode("utf-8")
        pb = [data[i:i + 1] for i in range(len(data))]     # 一开始就是 bytes 列表

        while len(pb) > 1:                                 # 长度守卫：逻辑写错也不会挂死
            best_i, best_r = -1, None                      # 直接记下标，不用先建 pairs
            for i in range(len(pb) - 1):
                r = self.ranks.get((pb[i], pb[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_r, best_i = r, i                  # 关键：把最小 rank 存下来

            if best_i < 0:                                 # 没有可合并的 pair
                break

            a, b = pb[best_i], pb[best_i + 1]
            out, i = [], 0                                 # 左到右、不重叠合并全部出现
            while i < len(pb):
                if i + 1 < len(pb) and pb[i] == a and pb[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(pb[i]); i += 1
            pb = out

        ids = tuple(self.tok2id[t] for t in pb)
        if use_cache:
            self._cache[piece] = ids
        return ids

    def _encode_text(self, text: str, use_cache: bool=True) -> list[int]:
        '''
        把输入文本编码为 token ID 序列。

        use_cache: 是否读写 pretoken 缓存。encode 用 True 换吞吐；
                   encode_iterable 用 False 换「内存与文本长度无关」，
                   代价是重复出现的 pretoken 会被反复重算。
        '''

        ids = []

        # 按照 special_tokens 先分， special_tokens 长串优先, 分的时候保留 特殊 token
        seg_list = [text]
        if self._special_token_split_re:
            seg_list = self._special_token_split_re.split(text)

        # 
        for seg in seg_list:
            if not seg: 
                continue

            sid = self.special_ids.get(seg)
            if sid is not None:
                ids.append(sid)
                continue

            for piece in PAT.findall(seg):
                _ids = self._encode_piece(piece, use_cache)
                ids.extend(_ids)

        return ids

    def encode(self, text: str) -> list[int]:
        '''
        把输入文本编码为 token ID 序列（全程走 pretoken 缓存）。
        '''
        return self._encode_text(text)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        # 给定字符串的可迭代对象（例如 Python 文件句柄），返回一个惰性产生 token ID 的生成器。这是无法直接装入内存的大文件高效分词所必需的。
        # 逐个字符串产出 id；不写缓存，保证内存不随文件增长
        for text in iterable:
            yield from self._encode_text(text, use_cache=True)

    def decode(self, ids: list[int]) -> str:
        # 把整数 ID 序列解码为文本。
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
):
    return Tokenizer(vocab, merges, special_tokens)


if __name__ == "__main__":

    test_data = {
        "TinyStoriesV2_GPT4_train_vocab": {
            "vocab_path": "out/TinyStoriesV2_GPT4_train_vocab.txt",
            "merges_path": "out/TinyStoriesV2_GPT4_train_merges.txt",
        },
        "TinyStoriesV2_GPT4_valid_vocab": {
            "vocab_path": "out/TinyStoriesV2_GPT4_valid_vocab.txt",
            "merges_path": "out/TinyStoriesV2_GPT4_valid_merges.txt",
        }
    }

    test_tag = "TinyStoriesV2_GPT4_train_vocab"
    vocab_path = test_data[test_tag]["vocab_path"]
    merges_path = test_data[test_tag]["merges_path"]
    
    tokenizer = Tokenizer.from_files(vocab_path, merges_path)

    text = "the cat ate"
    print(f"输入: \n{text}\n")
    print(f"编码中..., start_time: {time.time()}...")
    ids = tokenizer.encode(text)
    print(f"编码完成, end_time: {time.time()}...")
    print(ids)
    print(f"解码中..., start_time: {time.time()}...")
    print(tokenizer.decode(ids))
    print(f"解码完成, end_time: {time.time()}...")
