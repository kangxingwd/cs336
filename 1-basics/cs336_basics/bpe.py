#

import sys
from typing import BinaryIO
import regex as re
import os
from collections import defaultdict
import multiprocessing
import functools
import time

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}

def read_file(path: str) -> str:
    with open(path, "r", encoding='utf-8') as f:
        return f.read()

def save_vocab(vocab: dict[int, bytes], path: str):
    # with open(path, "w", encoding="utf-8") as f:
    #     for tid, tok_bytes in vocab.items():
    #         line = f"{tid} {tok_bytes.decode('utf-8', 'ignore')}\n"
    #         f.write(line)

    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n")
        for tid, tok_bytes in vocab.items():
            line = f'  "{tok_bytes.decode('utf-8', 'ignore')}": {tid},\n'
            f.write(line)
        f.write("}\n")

def save_merges(merges: list[tuple[bytes, bytes]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for m in merges:
            line = f"{m[0].decode('utf-8', 'ignore')} {m[1].decode('utf-8', 'ignore')}\n"
            f.write(line)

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

def get_pairs_freqs(word_freqs: dict[tuple[str, ...], int]) -> dict[tuple[str, str], int]:
    '''
    统计相邻字符对频次
    '''

    pairs_freqs = defaultdict(int)

    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue

        for i in range(len(word)-1):
            pair = (word[i], word[i+1])
            pairs_freqs[pair] += freq

    return pairs_freqs

def merge_word(pair: tuple[str, str], word_freqs: dict[tuple[str, ...], int]):
    '''
    合并 word_freqs 中的 pair

    word_freqs = {('l', 'o', 'w'): 3, ('n', 'e', 'w'): 2, ('y', 'e', 'a', 'r'): 2}
    pair = ('l', 'o')

    ->

    word_freqs = {('lo', 'w'): 3, ('n', 'e', 'w'): 2, ('y', 'e', 'a', 'r'): 2}

    
    '''

    need_del = []
    need_add = []
    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue

        if pair[0] not in word or pair[1] not in word:
            continue

        new_word = []
        i = 0
        word_len = len(word)
        while i < word_len:
            if i < word_len-1 and word[i] == pair[0] and word[i+1] == pair[1]:
                new_word.append(pair[0] + pair[1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        need_del.append(word)
        need_add.append((tuple(new_word), freq))

    for word in need_del:
        del word_freqs[word]
    for word, freq in need_add:
        word_freqs[word] += freq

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


def input_to_word_freqs(input_str: str, special_tokens: list[str]) -> dict[tuple[str, ...], int]:
    '''
    1. 过滤 special_tokens, 按照 special_tokens 将原始文本 input_str 切分为段 input_sec;
    2. 对每段进行 GPT2 正则切分，得到单词列表, 统计频次 word_freqs;
    3. 返回单词列表的频次字典
    '''
    # 按照特殊字符切分， 去掉特殊字符
    input_sec = multi_split(input_str, special_tokens)

    word_freqs = defaultdict(int)
    # 每段进行 find PAT
    # PAT： r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for sec in input_sec:
        # 用 re.finditer 
        for match in PAT.finditer(sec):
            word = match.group()
            # word_byte = word.encode('utf-8')
            # word_byte_seq = tuple(word_byte[i:i+1] for i in range(len(word_byte)))
            word_seq = tuple(word)
            # 统计所有单词的频次
            word_freqs[word_seq] += 1

    return word_freqs

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def handle_chunk(chunk: tuple[int, int], input_path: str, special_tokens: list[str]) -> dict[tuple[str, ...], int]:
    start, end = chunk
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    return input_to_word_freqs(chunk, special_tokens)

'''
byte-level BPE 训练内部步骤：

1. 读取 `input_path` 全部文本，转成 utf-8 bytes
2. 初始化词表：
   - 先分配 id 给 special_tokens（转 bytes）
   - 然后 0~255 分配给所有单字节 `bytes([i])`
3. 统计初始所有单词（这里的单词是按 GPT2 正则预切分后的 piece，每个 piece 拆成字符列表），统计频次字典
4. 循环：
   - 统计所有相邻字符对的频次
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

    debug = kwargs.get("debug", False)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"input_path not found: {input_path}")

    min_vocab_size = len(special_tokens) + 256
    if vocab_size < min_vocab_size:
        raise ValueError(f"vocab_size must be >= {min_vocab_size}")

    merges = []
    id2tok, tok2id = init_vocab(special_tokens)

    # 判断文件大小
    file_size = os.path.getsize(input_path)
    if file_size < 10 * 1024 * 1024:  # 10MB
        with open(input_path, "r", encoding='utf-8') as f:
            input_str = f.read()
    
        word_freqs: dict[tuple[str, ...], int] = input_to_word_freqs(input_str, special_tokens)

    else:
        if debug: print(f"文件过大({file_size} bytes)，使用多进程分块处理")

        chunks = []
        with open(input_path, "rb") as f:
            num_processes = 4
            boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

            chunks = list(zip(boundaries[:-1], boundaries[1:]))

            # chunks = []
            # # The following is a serial implementation, but you can parallelize this
            # # by sending each start/end pair to a set of processes.
            # for start, end in zip(boundaries[:-1], boundaries[1:]):
            #     f.seek(start)
            #     chunk = f.read(end - start).decode("utf-8", errors="ignore")
            #     # Run pre-tokenization on your chunk and store the counts for each pre-token
            #     chunks.append(chunk)

        if debug: 
            print(f"chunk boundaries: {boundaries}")
            print(f"chunks: {chunks}")

        word_freqs_list = []
        with multiprocessing.Pool(num_processes) as pool:
            word_freqs_list = pool.map(
                functools.partial(handle_chunk, 
                                  input_path=input_path, 
                                  special_tokens=special_tokens),
                chunks,
            )
        
        word_freqs = defaultdict(int)
        for freqs in word_freqs_list:
            for word, freq in freqs.items():
                word_freqs[word] += freq


    # print(f"初始单词频次: {word_freqs}")

    train_epoch = vocab_size - min_vocab_size
    for i in range(train_epoch):
        if debug:
            print(f"================= 第 {i} 轮 开始 {time.time()} =======================")

        # 统计相邻字符对子频次
        pairs = get_pairs_freqs(word_freqs)
        if not pairs:
            break

        # 取最高频，有一样的，按照顺序取第一个
        # best_pair = max(pairs, key=pairs.get)
        # best_pair, freq = max(pairs.items(), key=lambda x: (x[1], x[0]))
        best_pair = max(pairs, key=lambda x: (pairs[x], x))

        # 添加进 merges 列表
        merges.append((best_pair[0].encode('utf-8'), best_pair[1].encode('utf-8')))

        # 合并 freqs 里的序列， 把所有的 best 合并起来
        merge_word(best_pair, word_freqs)

        # 新增这个合并得到的子词到 vocab、分配新 id
        id2tok[len(id2tok)] = (best_pair[0] + best_pair[1]).encode('utf-8')

        if debug:
            print(f"================= 第 {i} 轮 结束 {time.time()} ========================")
            print(f'best: {best_pair}')
    
    return id2tok, merges

def test_1():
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

    # with open("vocab.txt", "w", encoding="utf-8") as f:
    #     for tid, tok_bytes in vocab.items():
    #         line = f"{tid} {tok_bytes}\n"
    #         f.write(line)

    # with open("merges.txt", "w", encoding="utf-8") as f:
    #     for m in merges:
    #         line = f"{m[0]} {m[1]}\n"
    #         f.write(line)

def test_TinyStoriesV2_GPT4():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    print(f"\n################### project_root: {project_root}")

    example_path = os.path.join(project_root, 'tests', "fixtures", "tinystories_sample_5M.txt")
    train_path = os.path.join(project_root, 'data', "TinyStoriesV2-GPT4-train.txt")
    valid_path = os.path.join(project_root, 'data', "TinyStoriesV2-GPT4-valid.txt")
    test_path = example_path
    test_tag = "tinystories_sample_5M"
    print(f"test_path: {test_path}")
    vocab_size = 500
    specials = ["<|endoftext|>"]

    begin_time = time.time()
    print(f"开始训练 BPE, vocab_size={vocab_size}, special_tokens={specials} start_time: {time.time()}...")

    vocab, merges = run_train_bpe(
        input_path=test_path,
        vocab_size=vocab_size,
        special_tokens=specials,
        debug=True,
    )

    end_time = time.time()
    print(f"训练耗时: {end_time - begin_time:.2f} 秒")

    # print("=== vocab (id -> bytes) ===")
    # for tid, tok_bytes in list(vocab.items())[:15]:
    #     print(tid, tok_bytes)
    # print("......")
    # for tid, tok_bytes in list(vocab.items())[256:]:
    #     print(tid, tok_bytes)
    
    # print("\n=== merges rules ===")
    # for m in merges:
    #     print(m)

    vocab_path = os.path.join(project_root, "out", f"{test_tag}_vocab.txt")
    save_vocab(vocab, vocab_path)

    merges_path = os.path.join(project_root, "out", f"{test_tag}_merges.txt")
    save_merges(merges, merges_path)

if __name__ == "__main__":
    '''
    BPE 训练
    1、读取文本, input_str;
    2、初始化 vocab 表(id2tok), 主要是 special_tokens + 256 个单字节；
    3、过滤 special_tokens, 按照 special_tokens 将原始文本 input_str 切分为段 input_sec;
    4、按照 GPT2 正则切分每段 input_sec, 得到单词列表, 统计频次 word_freqs;
    5、循环：
       1. 统计所有相邻字符对子频次 pairs_freqs;
       2. 取最高频 best_pair;
       3. 添加进 merges 列表;
       4. 合并 word_freqs 里的序列， 把所有的 best_pair 合并起来;
       5. 新增这个合并得到的子词到 vocab、分配新 id;

    '''

    test_1()

    # test_TinyStoriesV2_GPT4()


    # import cProfile, pstats
    # profiler = cProfile.Profile()
    # profiler.runcall(test_TinyStoriesV2_GPT4)
    # profiler.dump_stats("bpe.prof")
    # stats = pstats.Stats("bpe.prof")
    # stats.sort_stats(pstats.SortKey.TIME) # 按tottime排序，看自身热点
    # stats.print_stats(30)

