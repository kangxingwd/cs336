#

import sys
from typing import BinaryIO
import regex as re
import os
from collections import defaultdict, Counter
import multiprocessing
import functools
import time
from functools import lru_cache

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

def enc(tok: bytes) -> str:
    return "".join(B2U[b] for b in tok)

def dec(s: str) -> bytes:
    return bytes(U2B[c] for c in s)

# byte-level BPE 的关键：内部操作的"符号"必须是**字节**而不是字符。
# 为了保留字符串切分/合并的性能，这里用 latin-1 做 1 byte <-> 1 char 的映射：
#   "😀".encode("utf-8")            -> b'\xf0\x9f\x98\x80'      (4 bytes)
#   b'\xf0\x9f\x98\x80'.decode("latin-1") -> '\xf0\x9f\x98\x80' (4 chars，ord 就是字节值)
# 这样字符串操作语义和字节操作完全等价，且 max() 比较 ord 时顺序也与字节序一致。

@lru_cache(maxsize=None)
def pretoken_to_seq(piece: str) -> tuple[str, ...]:
    if piece.isascii():
        return tuple(piece)          # 快路径：ASCII 下 char == byte
    return tuple(piece.encode("utf-8").decode("latin-1"))


def seq_to_bytes(seq: str) -> bytes:
    return seq.encode("latin-1")

def read_file(path: str) -> str:
    with open(path, "r", encoding='utf-8') as f:
        return f.read()

def save_vocab(vocab: dict[int, bytes], path: str):
    # with open(path, "w", encoding="utf-8") as f:
    #     for tid, tok_bytes in vocab.items():
    #         line = f"{tid} {tok_bytes.decode('utf-8', 'ignore')}\n"
    #         f.write(line)

    with open(path, "w", encoding="utf-8") as f:
        for tid, tok_byte in vocab.items():
            f.write(f"{tid}\t{enc(tok_byte)}\n")
 
def save_merges(merges: list[tuple[bytes, bytes]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{enc(a)}\t{enc(b)}\n")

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


# =============================================================================
# merge 循环用到的 5 个数据结构
# 规模只跟"唯一 pretoken 数 / 唯一 pair 数"有关，基本不随语料字节数增长
# （TinyStories 2.2GB 全量实测：唯一 pretoken ≈ 6 万，唯一 pair ≈ 3.7 万）
#
#   word_freqs          word tuple -> 该 word 在语料里出现的次数
#   word_freqs_record   word tuple -> 该 word 内部所有相邻 pair（缓存，避免每轮重算）
#   pairs_freqs         pair -> 该 pair 在整个语料里的加权频次
#                         = sum(word_freqs[w] for w in pair_to_words[pair])
#   pair_to_words       pair -> 包含该 pair 的所有 word 的集合（倒排索引）
#                         merge 时靠它把"要改的 word"从 6 万个缩小到平均 28.5 个
#   freq_to_pairs       频次 -> 该频次下所有 pair 的集合（频次桶）
#                         让"每轮取最大频次的 pair"从 O(唯一 pair 数) 降到均摊 O(1)
#
# 不变式（invariant），任何时刻都应成立：
#   pairs_freqs[p]       == sum(word_freqs[w] for w in pair_to_words[p])
#   freq_to_pairs[f]     == {p for p, c in pairs_freqs.items() if c == f}
#   word_freqs_record[w] == [(w[i], w[i+1]) for i in range(len(w)-1)]
#
# 这三条是排查 merge 逻辑的最好抓手：破坏其中任何一条，典型症状就是
# "某个 pair 被反复选中、affected 为空空转一轮"或者"merge 顺序从第 N 条开始和参考实现不一致"。
# =============================================================================
def first_get_pairs_freqs(word_freqs: dict[tuple[str, ...], int], 
                    word_freqs_record: dict[tuple[str, ...], list[tuple[str, str]]],
                    pairs_freqs: dict[tuple[str, str], int],
                    pair_to_words : dict[tuple[str, str], set[tuple[str, ...]]],
                    freq_to_pairs: dict[int, set[tuple[str, str]]]) -> int:
    '''
    建立 merge 循环需要的全部索引，全量扫描，**只在训练开始时跑一次**。

    老写法是每轮 merge 都重新扫一遍 word_freqs 来统计 pairs_freqs，单轮 O(全部 word × 词长)，
    6 万个唯一 pretoken 上约 40 万次操作，1 万轮就是 40 亿次 —— 这是原来 596s 的大头之一。
    现在改成"全量扫一次建索引 + 之后由 merge_word 增量维护"，单轮成本只跟受影响的 word 数有关。

    入参：
      word_freqs        分词阶段的产物 word -> 频次（本函数只读，不修改）
    出参（就地填充，调用方先建好空容器传进来）：
      word_freqs_record word -> 该 word 内部所有相邻 pair
      pairs_freqs       pair -> 加权频次
      pair_to_words     pair -> 包含它的 word 集合
      freq_to_pairs     频次 -> 该频次下的所有 pair
    返回：
      cur_max_freq，当前最大频次（给频次桶的向下回退提供起点）
    '''
    cur_max_freq = 0

    if pairs_freqs:
        return 0

    # 第 1 步：全量扫一遍所有 word，把它拆成相邻 pair。
    # 三张表（word_freqs_record / pairs_freqs / pair_to_words）在这一趟里一起填，
    # 避免为了建不同的索引反复遍历同一个 word。
    for word, freq in word_freqs.items():
        # 单字符 word 没有 pair，但仍然要登记一个空列表：
        # 否则 merge_word 里 word_freqs_record[word] 会抛 KeyError
        if word not in word_freqs_record:
            word_freqs_record[word] = []

        if len(word) < 2:
            continue

        for i in range(len(word)-1):
            pair = (word[i], word[i+1])
            # 加权频次：这个 word 出现 freq 次，它的每个相邻 pair 都贡献 freq 次
            pairs_freqs[pair] += freq
            # 正向缓存：word -> 它包含的所有 pair（合并时用来"扣掉旧贡献"）
            word_freqs_record[word].append(pair)
            # 反向索引：pair -> 包含它的所有 word（合并时用来定位"受影响的 word"）
            pair_to_words[pair].add(word)

    # 第 2 步：按频次分桶，并记下初始最大频次。
    # 之后每轮取 argmax 就不用遍历 3.7 万项了，只看当前最高频的那一个桶（见 run_train_bpe）
    for pair, freq in pairs_freqs.items():
        freq_to_pairs[freq].add(pair)
        cur_max_freq = max(cur_max_freq, freq)
    
    return cur_max_freq

def merge_word(best_pair: tuple[str, str], 
               word_freqs: dict[tuple[str, ...], int], 
               word_freqs_record: dict[tuple[str, ...], list[tuple[str, str]]],
               pairs_freqs: dict[tuple[str, str], int],
               pair_to_words: dict[tuple[str, str], set[tuple[str, ...]]],
               freq_to_pairs: dict[int, set[tuple[str, str]]]):
    '''
    
    把 best_pair 这一条合并规则应用到所有包含它的 word 上，并**增量维护**前面那 5 个结构。
    单轮成本 ≈ O(受影响的 word 数 × 词长)，而不是 O(全部 word 数 × 词长)。

    例（把 ('l','o') 合并成 'lo'，三个 word 都会变）：
    word_freqs = {('l', 'o', 'w'): 3, ('n', 'o', 'w'): 2, ('a', 'l', 'o', 'n'): 2}
    word_freqs_record = {('l', 'o', 'w'): [('l', 'o'), ('o', 'w')], 
                            ('n', 'o', 'w'): [('n', 'o'), ('o', 'w')], 
                            ('a', 'l', 'o', 'n'): [('a', 'l'), ('l', 'o'), ('o', 'n')]}
    pairs_freqs = {('l', 'o'): 5, ('o', 'w'): 5, ('n', 'o'): 2,  ('a', 'l'): 2, ('o', 'n'): 2}
    best_pair = ('l', 'o')
    
    '''

    # 整个函数分三段，顺序必须是 A -> B -> C（先扣旧账，再算新词，最后记新账）：
    #   A. 把 affected 里每个 word 的"旧贡献"从 pairs_freqs / freq_to_pairs / pair_to_words 扣掉
    #   B. 在 word 内部做一次从左到右、不重叠的贪心合并，得到 new_word
    #   C. 把 new_word 的"新贡献"加回去，并把旧 word 从 word_freqs 里删掉

    # 先把频次缓存下来：循环里 best_pair 自身的频次会被逐 word 扣减（甚至扣到 0 被删键），
    # 而结尾还要用它去 freq_to_pairs 收尾，所以不能等到后面再取。
    # 紧随其后的 pair_to_words.pop 直接给出"需要改动的 word"集合：
    # 全量语料实测平均只有 28.5 个，而不是 6 万个 —— 这是整个加速的关键。
    # 用 pop 而不是 get 是有意的：best_pair 合并完就彻底消失，这条倒排索引不必再维护。
    best_pair_freq = pairs_freqs[best_pair]
    affected = pair_to_words.pop(best_pair, set()) 

    for word in affected:
        # ---------- A. 扣掉这个 word 的旧贡献 ----------
        # 必须扣它**所有**相邻 pair，而不只是 best_pair：
        # 合并之后配对整体变了（('l','o','w') -> ('lo','w')，('o','w') 这个 pair 就不存在了）
        for pair in word_freqs_record[word]:
            # 1) 先从"旧频次"的桶里摘掉自己。顺序不能反：
            #    一旦下面改了 pairs_freqs[pair]，就再也定位不到旧桶了
            freq_to_pairs[pairs_freqs[pair]].discard(pair)
            if not freq_to_pairs[pairs_freqs[pair]]: freq_to_pairs.pop(pairs_freqs[pair], None)
            # 2) 扣掉这个 word 的频次；扣到 0 说明该 pair 在语料里彻底消失，直接删键
            pairs_freqs[pair] -= word_freqs[word]
            if pairs_freqs[pair] <= 0:
                del pairs_freqs[pair]
            else:
                freq_to_pairs[pairs_freqs[pair]].add(pair)

            # 3) 倒排索引里也把这个 word 摘掉。同一个 pair 可能被很多 word 共享，
            #    所以是 discard（只摘自己），集合空了才删键
            pair_to_words[pair].discard(word)
            if not pair_to_words[pair]:
                del pair_to_words[pair]

        # ---------- B. 在 word 内部合并 best_pair ----------
        # 从左到右扫一遍，命中就吃掉两个符号、指针跳 2 格 —— 即"贪心 + 不重叠"。
        # 例：'aaa' 上合并 ('a','a') 得 'aa' + 'a'（不是 'a' + 'aa'）；'aaaa' 得 'aa' + 'aa'。
        # 这个顺序是 BPE 的定义，必须和参考实现一致；
        # 写成"先找出所有匹配位置再统一替换"很容易在连续重叠的场合出偏差。
        freq = word_freqs[word]
        new_word = []
        i = 0
        word_len = len(word)
        while i < word_len:
            if i < word_len-1 and word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                new_word.append(word[i] + word[i+1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        # ---------- C. 把 new_word 的新贡献加回索引 ----------
        # new_word_t 必须是 tuple：dict 的 key 和 set 的元素都要求 hashable，list 会直接 TypeError
        new_word_t = tuple(new_word)
        pair_list = []
        # 与 A 段相同的"先摘旧桶 -> 改频次 -> 再入新桶"顺序。
        # 新的 pair 在 pairs_freqs 里取到的默认值是 0，discard 作用在空桶上，无害
        for i in range(len(new_word)-1):
            _pair = (new_word[i], new_word[i+1])
            
            freq_to_pairs[pairs_freqs[_pair]].discard(_pair)
            if not freq_to_pairs[pairs_freqs[_pair]]: freq_to_pairs.pop(pairs_freqs[_pair], None)
            pairs_freqs[_pair] += freq
            freq_to_pairs[pairs_freqs[_pair]].add(_pair)
            
            pair_list.append(_pair)
            # 倒排索引登记 new_word（用 tuple 版本，list 不可哈希）
            pair_to_words[_pair].add(new_word_t)

        # 不同的旧 word 可能合并成同一个 new_word（前后缀相同的场景），所以是累加而不是赋值
        word_freqs[new_word_t] += freq
        # 同一个 new_word 的 pair 列表由它自身唯一确定，直接覆盖等价于合并
        word_freqs_record[new_word_t] = pair_list

        # 旧 word 已被完全替换（频次已经转移给 new_word），从两张表里删掉
        word_freqs.pop(word, None)
        word_freqs_record.pop(word, None)
    
    # ---------- 收尾：把 best_pair 彻底抹掉 ----------
    # 合并结束后语料里已经不存在 best_pair，它不应该再出现在任何结构里。
    # A 段处理每个 word 时其实已经把它从三处摘掉了（pair_to_words 在开头就 pop 了），
    # 这里再兜一次底（幂等），防止留下"pairs_freqs 里没有、频次桶里还留着"的脏项：
    # 一旦有脏项，max(freq_to_pairs[cur_max_freq]) 会选中它，而 pair_to_words 里已经没有它，
    # 于是 affected 为空、空转一轮，表现为"同一个 pair 被反复 merge 出来"。
    pairs_freqs.pop(best_pair, None)
    # 注意只摘 best_pair 自己，不能把整个桶 pop 掉：桶里还有同频的其它 pair
    freq_to_pairs[best_pair_freq].discard(best_pair)
    if not freq_to_pairs[best_pair_freq]:
        freq_to_pairs.pop(best_pair_freq, None)

def multi_split(input_str: str, special_tokens: list[str]) -> list[str]:
    '''
    按 special_token 把文本切成若干段，special_token 本身被丢弃（不参与 BPE 训练）。
    用一个正则的"或"一次扫完，比多次 str.split 少建临时列表；
    长的 token 排在前面，避免短的前缀（如 '<|'）先把长的（'<|endoftext|>'）吃掉。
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
    # 说明：findall 比 finditer 快约 40%（正则引擎一次产出 list，避免 Python 层逐个创建 match 对象）；
    # 频次统计的顺序不影响最终 merge 结果（合并的是"频次"，max 的并列比较用的是 pair 本身）
    for sec in input_sec:
        for w in PAT.findall(sec):
            word_freqs[pretoken_to_seq(w)] += 1
        
        # for word, cnt in Counter(PAT.findall(sec)).items():
        #     # 注意：必须按字节展开，不能按字符展开，
        #     # 否则多字节字符(如 '…' = e2 80 a6)会被当成单个符号，merge 结果和字节级 BPE 不一致
        #     word_freqs[pretoken_to_seq(word)] += cnt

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
            # 本机 6 物理核 / 12 逻辑核，4 个进程已经能跑满内存带宽；
            # 实测 4 -> 12 只快 17%，不用盲目加进程数，chunk 越小反而越省内存
            num_processes = 4
            # 切分锚点必须和语料里真实的 special token 一致。
            # 这里硬编码 b"<|endoftext|>"，换数据集（如 OWT）时要改成 special_tokens[0].encode()
            boundaries = find_chunk_boundaries(f, num_processes, special_tokens[0].encode())

            chunks = list(zip(boundaries[:-1], boundaries[1:]))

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
        
        # 各进程统计的是局部频次，这里按 word 逐个相加得到全局频次（加法与顺序无关）
        word_freqs = defaultdict(int)
        for freqs in word_freqs_list:
            for word, freq in freqs.items():
                word_freqs[word] += freq

    # 频次桶：freq -> 该频次下所有 pair。作用是把"每轮取最大频次 pair"从 O(唯一 pair 数) 降到均摊 O(1)。
    # 老写法 max(pairs_freqs, key=lambda x: (pairs_freqs[x], x)) 要遍历 3.7 万项，
    # 且 lambda 每项都要分配一个二元组再比较（实测 449ns/项），1 万轮就是 165s。
    freq_to_pairs: dict[int, set[tuple[str, str]]] = defaultdict(set)    # freq -> 该频次的所有 pair
    cur_max_freq: int = 0    # 当前最大频次；只在它那个桶空了的时候才向下退

    # print(f"初始单词频次: {word_freqs}")
    pairs_freqs = defaultdict(int)                                                  # pair -> 加权频次
    word_freqs_record = dict()                                                      # word -> 它内部所有的相邻 pair
    pair_to_words: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)   # pair -> 含它的 word 集合

    train_epoch = vocab_size - min_vocab_size
    for i in range(train_epoch):
        if debug:
            print(f"================= 第 {i} 轮 开始 {time.time()} =======================")

        # 首次统计相邻字符对频次：建立前面那 5 张索引表。
        # 有了 merge_word 的增量维护之后**只需要建一次**，实际只有第 0 轮会真正执行；
        # 保留这层判断是为了"语料里没有 pair（全是单字符 word）"时能干净地 break 出去。
        if not pairs_freqs:
            cur_max_freq = first_get_pairs_freqs(word_freqs, word_freqs_record, pairs_freqs, pair_to_words, freq_to_pairs)
            if not pairs_freqs:
                break

        # 取最高频的 pair；同频时取"pair 本身最大"的那个（与参考实现的 tie-break 语义一致）。
        # 因为内部符号是 latin-1 字符（ord 就等于字节值），tuple 的字典序比较和 bytes 比较完全等价。
        #
        # cur_max_freq 只在"它那个桶空了"时才向下退，整个训练累计退格次数远小于 merge 轮数，
        # 所以这个 while 均摊 O(1)；桶里同频的 pair 通常只有个位数，max() 的代价可以忽略。
        # 旧写法（保留作对比）：
        #   best_pair = max(pairs_freqs, key=pairs_freqs.get)
        #   best_pair = max(pairs_freqs, key=lambda x: (pairs_freqs[x], x))
        while cur_max_freq > 0 and not freq_to_pairs.get(cur_max_freq):
            cur_max_freq -= 1
        best_pair = max(freq_to_pairs[cur_max_freq])

        # 记录这条合并规则。内部符号是 latin-1 字符，写进 merges 时必须转回真实字节
        merges.append((seq_to_bytes(best_pair[0]), seq_to_bytes(best_pair[1])))

        # 把所有出现 best_pair 的地方合并掉，并增量更新那 5 个结构
        merge_word(best_pair, word_freqs, word_freqs_record, pairs_freqs, pair_to_words, freq_to_pairs)

        # 新合并出来的子词进词表，id 顺延；vocab 里存的同样是"真实字节"
        id2tok[len(id2tok)] = seq_to_bytes(best_pair[0] + best_pair[1])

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

    test_data = {
        "tinystories_sample_5M": {
            "input_path": os.path.join(project_root, 'tests', "fixtures", "tinystories_sample_5M.txt"),
            "vocab_size": 300,
            "special_tokens": ["<|endoftext|>"],
        },
        "TinyStoriesV2_GPT4_valid": {
            "input_path": os.path.join(project_root, 'data', "TinyStoriesV2-GPT4-valid.txt"),
            "vocab_size": 300,
            "special_tokens": ["<|endoftext|>"],
        },
        "TinyStoriesV2_GPT4_train": {
            "input_path": os.path.join(project_root, 'data', "TinyStoriesV2-GPT4-train.txt"),
            "vocab_size": 10000,
            "special_tokens": ["<|endoftext|>"],
        }
    }
    test_tag = "TinyStoriesV2_GPT4_valid"

    data = test_data[test_tag]
    test_path = data["input_path"]
    test_vocab_size = data["vocab_size"]
    test_special_tokens = data["special_tokens"]

    print(f"test_data: {data}")

    begin_time = time.time()
    print(f"开始训练 BPE, vocab_size={test_vocab_size}, special_tokens={test_special_tokens} start_time: {time.time()}...")

    vocab, merges = run_train_bpe(
        input_path=test_path,
        vocab_size=test_vocab_size,
        special_tokens=test_special_tokens,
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

def cPro_call(func: callable):
    import cProfile, pstats
    profiler = cProfile.Profile()
    profiler.runcall(func)
    profiler.dump_stats("bpe.prof")
    stats = pstats.Stats("bpe.prof")
    stats.sort_stats(pstats.SortKey.TIME) # 按tottime排序，看自身热点
    stats.print_stats(30)   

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

    # test_1()
    # cPro_call(test_1)

    # test_TinyStoriesV2_GPT4()
    cPro_call(test_TinyStoriesV2_GPT4)

    # import cProfile, pstats
    # profiler = cProfile.Profile()
    # profiler.runcall(test_TinyStoriesV2_GPT4)
    # profiler.dump_stats("bpe.prof")
    # stats = pstats.Stats("bpe.prof")
    # stats.sort_stats(pstats.SortKey.TIME) # 按tottime排序，看自身热点
    # stats.print_stats(30)

