# BPE 实现笔记

文件：`1-basics/cs336_basics/bpe.py`
产物：`out/*_vocab.txt`、`out/*_merges.txt`

实测（TinyStoriesV2-GPT4-train 2.23G，vocab 10000）：耗时 95.7s，峰值内存 ≈9.7G，merges 9743 条，最长 token `" accomplishment"`(15B)。

---

## 1. 训练主流程

1. **读语料**：`run_train_bpe(input_path, vocab_size, special_tokens)`
   - <10MB 直接整读；否则按 `<|endoftext|>` 对齐切块，4 进程分别统计后相加。

2. **初始化词表** `init_vocab`
   - id 0..S-1 给 special token；id S..S+255 给 256 个单字节。
   - `min_vocab_size = len(special) + 256`，`训练轮数 = vocab_size - min_vocab_size`。

3. **按 special token 切段** `multi_split`
   - special token 本身丢弃，不参与训练。
   - 正则前按长度降序排（防 `<|` 吃掉 `<|endoftext|>`），并 `re.escape`。

4. **预切分 + 聚合频次** `input_to_word_freqs`
   - 用 GPT-2 正则把每段切成"词"，按**字节**展开成 `tuple[str,...]`。
   - 聚合成 `word_freqs: {tuple: 频次}` —— 这是后面唯一的数据源。

5. **建索引 + merge 循环**
   - 第 0 轮：`first_get_pairs_freqs` 全量扫一遍，建 5 张表。
   - 每轮：选定 best_pair → 追加到 `merges` → `merge_word` 增量更新 → 新 token 进 `id2tok`。
   - 循环 `vocab_size - len(special) - 256` 次。

6. **序列化** `save_vocab` / `save_merges`
   - 每行 `id<TAB>token` 和 `tok_a<TAB>tok_b`，token 用 B2U 编码。

---

## 2. 核心要点

1. **必须 byte-level，不能 char-level**
   - Unicode 码点 15 万+，词表大且稀疏，必然 OOV。
   - UTF-8 字节只有 256 个基础符号，任何输入都能表示，永不 OOV。
   - 代价：token 可能是"半个汉字"的字节片段，不能当文本存。

2. **同一个 token 有 4 种形态，别混用**

   | 形态 | 类型 | 出现在 |
   |---|---|---|
   | 原始文本 | `str` | 读文件 |
   | 单字节序列 | `tuple[str,...]`（latin-1，ord=字节值）| `word_freqs` / `pairs_freqs` 的 key |
   | 真实字节 | `bytes` | 对外接口 `dict[int,bytes]` / `list[tuple[bytes,bytes]]` |
   | 可打印字符 | `str`（B2U 后）| vocab.txt / merges.txt |

3. **内部一律用 latin-1 表示字节**
   - `"😀".encode() → b'\xf0\x9f\x98\x80' → .decode('latin-1') → 4 个 char`。
   - 1 byte = 1 char，字符串的 `split`/`+`/索引/字典序比较全部等价于字节操作，比 bytes 元组快。
   - `ord(ch)` == 字节值 → `max()` 比较 tuple 与比较 bytes 结果一致。
   - 只在入口（`pretoken_to_seq`）和出口（`seq_to_bytes`）转换。

4. **预切分正则不能省**

   ```
   '(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
   ```
   - 限制合并边界：没有它，`"the cat"` 会被合并成一个 token，词表被高频短语占满。
   - 单个空格粘到后一个词前面（` ?\p{L}+`），所以 `" the"` 一体，merge 出 `Ġthe`。
   - `\s+(?!\S)` 管行尾/串尾空白；`\s+` 兜底管连续多空格（如 `"a␣␣b"`）。顺序不能换。
   - 预切分之后，**片段之间永不合并**。

5. **special token 的双重身份**
   - 训练时：硬切段，自身丢弃。
   - 编码时（下阶段 Tokenizer）：硬边界，任何 merge 不能跨越，直接映射到自己的 id。

6. **合并 = 贪心 + 不重叠 + 从左到右**
   ```
   'aaa'  + ('a','a')  →  'aa' + 'a'     （不是 'a' + 'aa'）
   'aaaa' + ('a','a')  →  'aa' + 'aa'
   ```
   - 写成"先找全部匹配位置再统一替换"会在重叠场景出错，且**不报错**，只是 merges 从第 N 条开始分叉。

7. **同频 tie-break：取字典序最大的 pair**
   - `max(freq_to_pairs[cur_max_freq])`，等价于 `max(pairs, key=lambda p:(freq[p], p))`。
   - 这条规则决定 merges 的完全确定性（与遍历顺序无关）。

8. **id 分配有两条硬约束**
   - `len(merges) == vocab_size - len(special) - 256`。
   - id 从 0 严格连续无空号；第 i 条 merge 的 id = `len(special)+256+i`。

9. **序列化必须用 B2U**
   - 直接 `decode('utf-8','ignore')` 会把 `0x80–0xFF` 共 128 个单字节 token 全变成空串（多对一，不可还原）；空格/换行还会撞分隔符。
   - `bytes_to_unicode()`：188 个可打印字节映射成自身，其余 68 个映射到 `U+0100` 起。
   - 满足三条：单射 / 1 byte = 1 char / **输出不含任何空白或控制字符**。
   - 所以 `\t` 分隔字段、`\n` 分隔记录是安全的；文件是合法 UTF-8，可读可 diff，`Ġthe` 一眼看出是 `" the"`。
   - 读回来必须逐字符查表：`bytes(U2B[c] for c in s)`；**不能用 `.encode('utf-8')`**（`Ġ` 本身是 2 字节）。

---

## 3. 优化要点（按收益从大到小）

1. **聚合频次 —— 算法级，最大收益**
   - 2.23G 语料有近 10 亿 token，但只有 **6 万个唯一 pretoken**。
   - 先聚合成 `word_freqs` 再迭代，成本从"按 token 数"变成"按唯一 pretoken 数"。
   - 总成本里**不再含 N**（语料 token 数）。

2. **五表 + 增量维护（核心）**
   - 关键观察：merge 只影响"含 best_pair 的 word"，平均 **28.5 个**，不是 6 万个。
   - 五张表：`word_freqs` / `word_freqs_record` / `pairs_freqs` / `pair_to_words` / `freq_to_pairs`。
   - `merge_word` 三段固定顺序：
     1. 从 affected word 扣掉**所有**相邻 pair 的旧贡献；
     2. word 内部贪心合并不重叠；
     3. 把 new_word 的新贡献加回，删旧 word。
   - 第 1 步必须扣所有相邻 pair：`('l','o','w')→('lo','w')` 后 `('o','w')` 也不存在了。只扣 best_pair 会残留虚高。

3. **倒排索引 `pair_to_words`**
   - `pair → 含它的 word 集合`，把"要改的 word"从 6 万缩到 28.5，是提速的关键。
   - 用 `pop` 而非 `get`：best_pair 合并后彻底消失，索引不必再维护。

4. **频次桶 `freq_to_pairs` + `cur_max_freq` 单调回退**
   - 把每轮 argmax 从 `O(唯一 pair 数)=3.7万` 降到均摊 `O(1)`。
   - 旧写法 `max(pairs, key=lambda x:(pairs[x],x))` 实测 449ns/项，1 万轮 ≈165s。
   - **只需向下退，不需要向上调**：新产生的 pair 只来自 affected word，其频次 ≤ `best_pair_freq` = 当前 `cur_max_freq`。单调性严格成立。

5. **索引只建一次**
   - `first_get_pairs_freqs` 只在第 0 轮执行（`if not pairs_freqs` 保护）。
   - 保留这层 `if` 是为了"语料完全没有 pair"时能干净 break。

6. **小项**
   - `@lru_cache` 包 `pretoken_to_seq`（6 万条目被命中几百万次）。
   - `PAT.findall` 比 `finditer` 快约 40%。
   - 多进程按 chunk 统计局部 Counter，最后逐 word 相加（加法与顺序无关）。

7. **负结果：堆进程没用**
   - 4 → 12 进程只快 17%。瓶颈在单进程的 merge 循环（Python 解释器开销），不在 IO/分词。
   - 典型的 Amdahl：能并行的部分本来只占小头。所以精力放在 1–4 上。

8. **复杂度对照**

   | 阶段 | 朴素 | 现在 |
   |---|---|---|
   | 建索引 | 每轮重扫 | 全程一次 |
   | 每轮取 argmax | O(P)=3.7万 | 均摊 O(1) |
   | 每轮 merge | O(W×L)=6万×L | O(28.5×L) |
   | 总计 | O(R×(W+P)×L) | O(W + R×28.5×L) |

   N=token 数，W=唯一 pretoken，P=唯一 pair，R=merge 轮数，L=平均词长。

---

## 4. 常见的坑

| # | 症状 | 原因 | 修法 |
|---|---|---|---|
| 1 | 某 pair 被反复选中，`affected` 为空空转 | 频次桶有脏项：`pairs_freqs` 已删但 `freq_to_pairs` 还留着 | 收尾 `pairs_freqs.pop(best_pair)` + 只 discard 自己（别 pop 整个桶）|
| 2 | merges 从第 N 条开始和参考实现分叉 | tie-break 不同，或合并写成了"全局替换" | 用 `max(桶内 tuple)`；合并写成 `i+=2` 的贪心不重叠 |
| 3 | 词表出现跨空格的 token | 预切分漏分支，或没先切 special token | 检查 5 段正则是否完整；先 `multi_split` 再 `findall` |
| 4 | `from_files` 少了 128 个基础 token | 序列化用了 `decode('utf-8','ignore')` | 用 `enc/dec` + B2U |
| 5 | 读回 token 字节数不对（变长）| 用了 `.encode('utf-8')` | `bytes(U2B[c] for c in s)` |
| 6 | 中文/emoji 编码时 KeyError | 预切分按**字符**展开 | 按**字节**展开（`pretoken_to_seq`）|
| 7 | 多进程结果与单进程不一致 | chunk 边界没对齐 special token，跨块单词被切断 | 边界必须落在 special token 起始处（**不报错，只错频次**）|
| 8 | `KeyError: word_freqs_record[word]` | 单字符 word 没登记空列表 | 建表时先 `record[word]=[]` 再判 `len<2` |
| 9 | `TypeError: unhashable` | new_word 用 list 当 key/set 元素 | 转成 tuple |
| 10 | 不同旧 word 合并成同一 new_word 时频次丢失 | 用赋值而非累加 | `word_freqs[new] += freq` |

---

## 5. 验证清单（可写成测试）

1. 五表不变式（训练中随时可断言）：
   ```
   pairs_freqs[p]       == sum(word_freqs[w] for w in pair_to_words[p])
   freq_to_pairs[f]     == {p for p,c in pairs_freqs.items() if c==f}
   word_freqs_record[w] == [(w[i],w[i+1]) for i in range(len(w)-1)]
   ```
2. `tok[0] == b'<|endoftext|>'`，`tok[1..256] == bytes 0..255`。
3. `sorted(tok) == range(vocab_size)`（id 连续）。
4. `len(merges) == vocab_size - len(special) - 256`。
5. `dec(enc(tok)) == tok` 全量成立。
6. 同一语料跑两次，merges 逐条相同。

本次 2–6 全部通过（vocab 10000 / merges 9743）。

---

## 6. 待办

1. **Tokenizer.encode 会成为下一个性能坑**：朴素"每轮扫一遍 merges"是 O(9743×L)。
   - 正确做法：先把 merges 转成 `pair → rank` 字典，每次找 rank 最小的相邻 pair。
   - 注意语义切换：训练是"频次优先"，编码是"**rank 优先**"，顺序即优先级，不能贪心最长匹配。
2. 编码时 special token 必须是硬边界，先切段再逐段 BPE。
3. `handle_chunk` 里 `b"<|endoftext|>"` 是硬编码，跑 OWT 前改成 `special_tokens[0].encode()`。
4. 内存 9.7G 偏高，主因 `pair_to_words`（3.7 万 set × 28.5 个 tuple 引用）。
   - 方向：改成 `pair → array('i')` 存 word id，或分批处理。
5. 补 `tests/test_bpe.py`，把第 5 节断言固化，后续任何优化都能一键回归。
